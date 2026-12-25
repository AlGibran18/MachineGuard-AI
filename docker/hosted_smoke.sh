#!/usr/bin/env bash
# Check the free hosting setup on the system and memory limit of Streamlit Community Cloud. The checkout is read-only.
set -euo pipefail

docker run --rm --cpus 2 --memory 2700m --memory-swap 2700m \
    --volume "$PWD:/mount/src/app:ro" --workdir /mount/src/app \
    --env PYTHONDONTWRITEBYTECODE=1 --env PYTHONPATH=/mount/src/app \
    python:3.12-slim-bullseye bash -euc '
        pip install --quiet --root-user-action=ignore uv
        uv pip install --quiet --system --requirement src/dashboard/requirements.txt
        uv pip check --system
        python docker/hosted_smoke.py'
