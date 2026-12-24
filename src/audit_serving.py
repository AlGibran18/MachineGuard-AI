"""Check every served AI4I validation result against its artifacts and measure the API."""

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import httpx
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.anomaly.artifacts import ReferenceDetector, load_reference_detector
from src.api.schemas import MAX_BATCH_ROWS
from src.data.ai4i import DEFAULT_DATA_PATH
from src.models.artifacts import SCORE_ATOL, SCORE_RTOL, VerifiedModel, load_run_validation
from src.models.margins import matches_score, reconstructs_margin
from src.track_experiment import tracking_uri


API_FIELDS = (
    "machine_type", "air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min",
)
STARTUP_TIMEOUT_SECONDS = 120
WARMUP_REQUESTS = 50
BATCH_TIMINGS = 5


def api_readings(inputs: pd.DataFrame) -> list[dict]:
    casts = (str, float, float, int, float, int)
    return [
        {field: cast(value) for field, cast, value in zip(API_FIELDS, casts, row)}
        for row in inputs.itertuples(index=False, name=None)
    ]


def compare_responses(responses: list[dict], model: VerifiedModel, reference: ReferenceDetector,
                      validation: pd.DataFrame, run_id: str) -> dict:
    """Require every served score, decision, explanation, and identity to match the saved artifacts."""
    expected = model.failure_probabilities
    anomalies = reference.detector.score(validation)
    if len(responses) != len(expected):
        raise ValueError("The API did not answer every validation observation.")
    for index, response in enumerate(responses):
        missing = {"prediction", "explanation", "anomaly"} - response.keys()
        if missing:
            raise ValueError(f"Validation row {index} has no {', '.join(sorted(missing))}.")

    predictions = [response["prediction"] for response in responses]
    results = [response["anomaly"] for response in responses]
    scores = np.array([item["failure_probability"] for item in predictions])
    served_anomalies = np.array([item["anomaly_score"] for item in results])
    checks = {
        "failure_scores": np.allclose(scores, expected, rtol=SCORE_RTOL, atol=SCORE_ATOL),
        "failure_alerts": [item["alert"] for item in predictions] == (expected >= model.threshold).tolist(),
        "anomaly_scores": np.allclose(served_anomalies, anomalies, rtol=SCORE_RTOL, atol=SCORE_ATOL),
        "anomaly_flags": [item["is_anomaly"] for item in results]
        == (anomalies >= reference.detector.threshold).tolist(),
        "explanations": all(
            reconstructs_margin(item["base_margin"], [part["contribution"] for part in item["contributions"]],
                                item["raw_margin"]) and matches_score(item["raw_margin"], score)
            for item, score in zip((response["explanation"] for response in responses), scores)
        ),
        "model_identity": {item["model_run_id"] for item in predictions} == {run_id},
        "detector_identity": {(item["detector_run_id"], item["detector_version"]) for item in results}
        == {(reference.run_id, reference.version)},
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"The API differs from the saved artifacts. Failed checks: {', '.join(failed)}.")
    return {
        "observations": len(responses),
        "failure_alerts": int(sum(item["alert"] for item in predictions)),
        "anomaly_flags": int(sum(item["is_anomaly"] for item in results)),
        "max_failure_score_difference": float(np.max(np.abs(scores - expected))),
        "max_anomaly_score_difference": float(np.max(np.abs(served_anomalies - anomalies))),
        "checks": sorted(checks),
    }


def compare_batch(batches: list[dict], analyses: list[dict]) -> dict:
    """Require every batch result to equal the response of a single request exactly."""
    items = [(batch, item) for batch in batches for item in batch["items"]]
    if len(items) != len(analyses):
        raise ValueError("The batch route did not answer every validation observation.")
    for index, ((batch, item), single) in enumerate(zip(items, analyses)):
        prediction, anomaly = single["prediction"], single["anomaly"]
        expected = {
            "failure_probability": prediction["failure_probability"], "alert": prediction["alert"],
            "anomaly_score": anomaly["anomaly_score"], "is_anomaly": anomaly["is_anomaly"],
            "leading": single["explanation"]["contributions"][0], "prediction_id": None,
        }
        if item != expected or batch["model_run_id"] != prediction["model_run_id"]:
            raise ValueError(f"Validation row {index} has a different result in the batch route.")
    return {"observations": len(items), "requests": len(batches), "exact_matches": len(items)}


def summarize_latency(seconds: list[float]) -> dict[str, float]:
    p50, p95, p99 = np.percentile(np.asarray(seconds) * 1000, [50, 95, 99])
    return {"p50_ms": round(float(p50), 2), "p95_ms": round(float(p95), 2), "p99_ms": round(float(p99), 2)}


def process_memory(pid: int) -> dict[str, float] | None:
    """Read current and peak resident memory on Linux."""
    try:
        lines = Path(f"/proc/{pid}/status").read_text(encoding="ascii").splitlines()
    except OSError:
        return None
    values = {line.split(":")[0]: int(line.split()[1]) / 1024 for line in lines if line.startswith(("VmRSS", "VmHWM"))}
    return {"current_mib": round(values["VmRSS"], 1), "peak_mib": round(values["VmHWM"], 1)}


@contextmanager
def running_api(store: Path, run_id: str) -> Iterator[tuple[str, int, float]]:
    """Start the API on a free loopback port with a temporary prediction history."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with TemporaryDirectory(prefix="machineguard-audit-") as temporary, (Path(temporary) / "api.log").open("w+") as log:
        environment = {
            **os.environ, "MACHINEGUARD_MLFLOW_STORE": str(store.resolve()), "MACHINEGUARD_MODEL_RUN_ID": run_id,
            "MACHINEGUARD_PREDICTION_DB": str(Path(temporary) / "predictions.sqlite3"),
            # The audit measures the API at full speed, so the limit must stay out of the way.
            "MACHINEGUARD_REQUESTS_PER_MINUTE": "1000000",
        }
        for name in ("MACHINEGUARD_MODEL_VERSION", "MACHINEGUARD_GATE_EVIDENCE", "MACHINEGUARD_MODEL_SELECTION_PATH",
                     "MACHINEGUARD_API_KEYS_FILE"):
            environment.pop(name, None)
        start = perf_counter()
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.api.app:app", "--host", "127.0.0.1", "--port", str(port),
             "--no-access-log"],
            cwd=Path(__file__).resolve().parents[1], env=environment, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            url = f"http://127.0.0.1:{port}"
            while True:
                try:
                    if httpx.get(f"{url}/health", timeout=2, trust_env=False).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                if process.poll() is not None or perf_counter() - start > STARTUP_TIMEOUT_SECONDS:
                    log.seek(0)
                    raise ValueError(f"The API did not become ready.\n{log.read()[-2000:]}")
                sleep(0.05)
            yield url, process.pid, perf_counter() - start
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def replay(send: Callable[[dict], dict], readings: list[dict], clients: int) -> tuple[list[dict], float]:
    start = perf_counter()
    with ThreadPoolExecutor(clients) as pool:
        responses = list(pool.map(send, readings))
    return responses, len(readings) / (perf_counter() - start)


def audit(store: Path, run_id: str, data_path: Path, clients: int, samples: int) -> dict:
    client = MlflowClient(tracking_uri=tracking_uri(store))
    model, validation = load_run_validation(client, client.get_run(run_id), data_path)
    reference = load_reference_detector(client)
    readings = api_readings(validation.X)

    with running_api(store, run_id) as (url, pid, startup), httpx.Client(
        base_url=url, timeout=30, trust_env=False, limits=httpx.Limits(max_connections=clients)
    ) as http:
        idle = process_memory(pid)

        def sender(route: str) -> Callable[[dict], dict]:
            return lambda payload: http.post(route, json=payload).raise_for_status().json()

        analyses, analyze_rate = replay(sender("/analyze"), readings, clients)
        parity = compare_responses(analyses, model, reference, validation.X, run_id)
        predictions, predict_rate = replay(sender("/predict"), readings, clients)
        if [item["failure_probability"] for item in predictions] != [
            item["prediction"]["failure_probability"] for item in analyses
        ]:
            raise ValueError("The /predict and /analyze routes returned different failure scores.")

        batches = [{"observations": readings[start:start + MAX_BATCH_ROWS]} for start in range(0, len(readings), MAX_BATCH_ROWS)]
        parity["batch"] = compare_batch([sender("/analyze/batch")(batch) for batch in batches], analyses)
        durations = []
        for _ in range(BATCH_TIMINGS):
            start = perf_counter()
            sender("/analyze/batch")(batches[0])
            durations.append(perf_counter() - start)

        latency = {}
        for route in ("/predict", "/analyze"):
            send, durations = sender(route), []
            for payload in readings[:WARMUP_REQUESTS]:
                send(payload)
            for index in range(samples):
                start = perf_counter()
                send(readings[index % len(readings)])
                durations.append(perf_counter() - start)
            latency[route] = summarize_latency(durations)
        loaded = process_memory(pid)

    return {
        "run_id": run_id,
        "parity": parity,
        "performance": {
            "startup_seconds": round(startup, 2),
            "sequential_latency": {"requests": samples, **latency},
            "throughput_requests_per_second": {
                "clients": clients, "/predict": round(predict_rate, 1), "/analyze": round(analyze_rate, 1),
            },
            "batch": {
                "rows": len(batches[0]["observations"]), "median_seconds": round(float(np.median(durations)), 3),
                "rows_per_second": round(len(batches[0]["observations"]) / float(np.median(durations))),
            },
            "memory_after_startup": idle,
            "memory_after_load": loaded,
        },
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="Verified MLflow model run to serve")
    parser.add_argument("--store", type=Path, default=Path("mlruns"), help="Local MLflow store directory")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the original AI4I CSV")
    parser.add_argument("--clients", type=int, default=8, help="Parallel clients for the replay")
    parser.add_argument("--samples", type=int, default=200, help="Sequential requests per route for latency")
    args = parser.parse_args()
    if args.clients < 1 or args.samples < 1:
        parser.error("Use at least one client and one latency sample.")
    try:
        result = audit(args.store, args.run_id, args.data, args.clients, args.samples)
    except (OSError, KeyError, ValueError, httpx.HTTPError, MlflowException) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
