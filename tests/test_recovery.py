import json
import runpy
import sqlite3
from pathlib import Path
from zipfile import ZipFile

import pytest


@pytest.fixture
def recovery(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "docker"
    monkeypatch.syspath_prepend(str(directory))
    return runpy.run_path(str(directory / "recovery.py"))


def backup_fixture(recovery, tmp_path):
    current = {
        "image": "ghcr.io/example/machineguard@sha256:" + "a" * 64,
        "revision": "b" * 40,
        "run_id": "c" * 32,
        "monitoring": True,
    }
    (tmp_path / "history.json").write_text(
        json.dumps({"last_healthy": current, "previous": None}), encoding="utf-8"
    )
    (tmp_path / "model-state.tar.gz").write_bytes(b"sample state stream")
    archive = tmp_path / "backup.zip"
    recovery["pack_backup"](tmp_path, archive)
    return archive, current


def test_backup_round_trip_and_preserve_existing_archive(recovery, tmp_path):
    archive, current = backup_fixture(recovery, tmp_path)
    restored = tmp_path / "restored"
    restored.mkdir()
    record, previous, digest = recovery["unpack_backup"](archive, restored)
    assert record.run_id == current["run_id"]
    assert record.image == current["image"]
    assert previous is None
    assert len(digest) == 64
    assert (restored / "model-state.tar.gz").read_bytes() == b"sample state stream"

    original = archive.read_bytes()
    with pytest.raises(FileExistsError):
        recovery["pack_backup"](tmp_path, archive)
    assert archive.read_bytes() == original


def test_same_image_model_rollbacks_preserve_registry_binding(recovery, tmp_path):
    from run_demo import Release, initialize_history, read_history, release_record, write_history

    image = "ghcr.io/example/machineguard@sha256:" + "a" * 64
    revision = "b" * 40
    initial = Release(image, revision, "c" * 32, True, "1", "evidence/registry/" + "d" * 32 + ".json")
    candidate = Release(image, revision, "e" * 32, True, "2", "evidence/registry/" + "f" * 32 + ".json")
    with sqlite3.connect(tmp_path / "history.db") as connection:
        initialize_history(connection)
        write_history(connection, initial, None, None)
        write_history(connection, candidate, initial, None)
        assert read_history(connection) == (candidate, initial)
        legacy = json.loads(connection.execute("SELECT last_healthy FROM releases WHERE id = 1").fetchone()[0])
        assert set(legacy) == {"image", "revision", "run_id", "monitoring"}
        write_history(connection, initial, candidate, initial)
        assert read_history(connection) == (initial, candidate)

    assert recovery["parse_history"]({"last_healthy": release_record(initial), "previous": release_record(candidate)}) == (initial, candidate)


@pytest.mark.parametrize("name", ["history.json", "model-state.tar.gz"])
def test_backup_rejects_modified_payload(recovery, tmp_path, name):
    archive, _ = backup_fixture(recovery, tmp_path)
    corrupt = tmp_path / "corrupt.zip"
    with ZipFile(archive) as source, ZipFile(corrupt, "w") as target:
        for entry in source.namelist():
            data = source.read(entry)
            target.writestr(entry, data + b"altered" if entry == name else data)
    restored = tmp_path / "restored"
    restored.mkdir()
    with pytest.raises(ValueError, match="Backup checksum mismatch"):
        recovery["unpack_backup"](corrupt, restored)
