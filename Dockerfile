FROM python:3.12-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    GIT_PYTHON_REFRESH=quiet \
    MLFLOW_DISABLE_TELEMETRY=true
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 machineguard \
    && useradd --uid 10001 --gid 10001 --create-home machineguard \
    && install -d -o machineguard -g machineguard /state /access/api /access/clients \
    && touch /state/.machineguard-volume /access/api/.machineguard-volume /access/clients/.machineguard-volume

COPY requirements.txt requirements-mlflow.txt requirements-dashboard.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt -r requirements-mlflow.txt -r requirements-dashboard.txt \
    && python -m pip check

COPY src/ ./src/
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY docker/prepare_model.py docker/smoke.py docker/monitoring_smoke.py docker/feedback_smoke.py docker/analysis_smoke.py docker/access_smoke.py docker/simulator_smoke.py docker/public_smoke.py ./docker/

ARG MACHINEGUARD_IMAGE_REVISION
ENV MACHINEGUARD_IMAGE_REVISION=${MACHINEGUARD_IMAGE_REVISION}

USER machineguard
