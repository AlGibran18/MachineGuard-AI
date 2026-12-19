"""Version a qualified feedback export or verify an existing snapshot."""

import argparse
import csv
import json
from pathlib import Path

from src.data.ai4i import DEFAULT_DATA_PATH
from src.data.feedback_snapshots import DEFAULT_SNAPSHOT_STORE, create_snapshot, load_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-store", type=Path, default=DEFAULT_SNAPSHOT_STORE)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--feedback", type=Path)
    action.add_argument("--snapshot-id")
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    if args.snapshot_id and args.expected_sha256:
        parser.error("--expected-sha256 is only used when creating a snapshot.")
    try:
        if args.feedback:
            manifest = create_snapshot(args.feedback, args.snapshot_store, args.data,
                                       expected_sha256=args.expected_sha256)
        else:
            manifest, _ = load_snapshot(args.snapshot_store, args.snapshot_id, args.data)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(manifest, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
