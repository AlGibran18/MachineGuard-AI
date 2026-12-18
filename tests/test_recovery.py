import json
import runpy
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
