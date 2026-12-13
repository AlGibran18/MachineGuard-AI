"""Restore and verify the original AI4I CSV from its UCI archive."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from src.data.ai4i import BENCHMARK_SHA256, DEFAULT_DATA_PATH, UCI_ARCHIVE_URL


def restore_ai4i(path: Path, archive_path: Path | None = None) -> None:
    """Verify a local dataset or restore it without replacing an existing file."""
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != BENCHMARK_SHA256:
            raise ValueError(f"Existing CSV differs from the benchmark. Move it aside before restoring {path}.")
        return

    if archive_path is None:
        with urlopen(UCI_ARCHIVE_URL, timeout=30) as response:
            archive_bytes = response.read()
    else:
        archive_bytes = archive_path.read_bytes()

    member = DEFAULT_DATA_PATH.name
    with ZipFile(BytesIO(archive_bytes)) as archive:
        try:
            csv_bytes = archive.read(member)
        except KeyError as error:
            raise ValueError(f"The UCI archive is missing {member}.") from error

    if sha256(csv_bytes).hexdigest() != BENCHMARK_SHA256:
        raise ValueError("Archived CSV SHA-256 differs from the original benchmark.")

    path.parent.mkdir(parents=True, exist_ok=True)
    output = path.open("xb")
    try:
        with output:
            output.write(csv_bytes)
    except OSError:
        path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an already downloaded UCI ZIP archive")
    args = parser.parse_args()

    try:
        restore_ai4i(DEFAULT_DATA_PATH, args.archive)
    except (OSError, ValueError, BadZipFile) as error:
        parser.error(str(error))
    print(f"Verified {DEFAULT_DATA_PATH} with SHA-256 {BENCHMARK_SHA256}")


if __name__ == "__main__":
    main()
