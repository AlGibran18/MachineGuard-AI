from hashlib import sha256
from zipfile import ZipFile

import pytest

from src.data import restore_ai4i


def test_restoration_preserves_bytes_and_is_repeatable(tmp_path, monkeypatch):
    archive_path = tmp_path / "uci.zip"
    destination = tmp_path / "raw" / "ai4i2020.csv"
    content = b"Type,Machine failure\r\nL,0\r\n"
    monkeypatch.setattr(restore_ai4i, "BENCHMARK_SHA256", sha256(content).hexdigest())
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("ai4i2020.csv", content)

    restore_ai4i.restore_ai4i(destination, archive_path)
    restore_ai4i.restore_ai4i(destination, tmp_path / "unused.zip")

    assert destination.read_bytes() == content


def test_restoration_rejects_an_archive_with_different_csv_bytes(tmp_path):
    archive_path = tmp_path / "changed.zip"
    destination = tmp_path / "ai4i2020.csv"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("ai4i2020.csv", b"changed content")

    with pytest.raises(ValueError, match="Archived CSV SHA-256 differs"):
        restore_ai4i.restore_ai4i(destination, archive_path)

    assert not destination.exists()


def test_restoration_keeps_an_existing_modified_csv(tmp_path):
    destination = tmp_path / "ai4i2020.csv"
    destination.write_bytes(b"local edits")

    with pytest.raises(ValueError, match="Existing CSV differs"):
        restore_ai4i.restore_ai4i(destination)

    assert destination.read_bytes() == b"local edits"
