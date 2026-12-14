#!/usr/bin/env bash
set -euo pipefail

script_dir="$(dirname -- "${BASH_SOURCE[0]}")"
if command -v python3 >/dev/null; then
    exec python3 "$script_dir/run_demo.py" "$@"
fi
exec python "$script_dir/run_demo.py" "$@"
