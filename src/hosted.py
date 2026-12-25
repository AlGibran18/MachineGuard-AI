"""Run the whole demo inside one Streamlit app, for free hosting that starts a single process."""

import atexit
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

from src.access_keys import CLIENT_KEY_FILE, GUEST_KEY_FILE, KEYS_FILE, create_key, write_private
from src.dashboard.access import PUBLIC_DOMAIN, SESSION_LIMIT
from src.source_revision import source_revision


PREPARE_TIMEOUT_SECONDS = 600
API_TIMEOUT_SECONDS = 180
RETRY_SECONDS = 60
SIMULATOR_INTERVAL = "10"
# All visitors share the guest key, so its limit protects the API from everyone together.
GUEST_REQUESTS_PER_MINUTE = 3000


class DemoError(Exception):
    """The demo could not start. The log of the host has the details."""


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class HostedDemo:
    """Prepare the model, then keep the API and the simulator running next to the dashboard."""

    def __init__(self, repository: Path) -> None:
        self.repository, self.lock = repository, Lock()
        self.revision: str | None = None
        self.state: Path | None = None
        self.processes: list[subprocess.Popen] = []
        self.failed_at: float | None = None
        atexit.register(self.stop)

    def ensure(self) -> None:
        """Start the demo once. Start it again after a code update or when one of its processes ended."""
        with self.lock:
            revision = source_revision(self.repository)
            if self.processes and revision == self.revision and all(item.poll() is None for item in self.processes):
                return
            if self.failed_at is not None and revision == self.revision and monotonic() - self.failed_at < RETRY_SECONDS:
                raise DemoError("The last start failed.")
            self.stop()
            self.revision, self.failed_at = revision, None
            try:
                self._start()
            except (OSError, ValueError, subprocess.SubprocessError, DemoError) as error:
                self.stop()
                self.failed_at = monotonic()
                print(f"The hosted demo could not start. {error}", file=sys.stderr, flush=True)
                raise DemoError("The demo could not start.") from error

    def _start(self) -> None:
        # Nothing is written to the checkout, because the host restarts the app when its files change.
        self.state = state = Path(tempfile.mkdtemp(prefix="machineguard-"))
        environment = {
            **os.environ, "PYTHONPATH": str(self.repository), "GIT_PYTHON_REFRESH": "quiet", "MLFLOW_DISABLE_TELEMETRY": "true",
        }
        subprocess.run(
            [sys.executable, "docker/prepare_model.py"], cwd=self.repository, check=True, timeout=PREPARE_TIMEOUT_SECONDS,
            env={**environment, "MACHINEGUARD_WORKSPACE": str(self.repository), "MACHINEGUARD_STATE": str(state)},
        )

        keys, url = state / "keys.json", f"http://127.0.0.1:{free_port()}"
        for name, role, limit in (("guest", "guest", GUEST_REQUESTS_PER_MINUTE), ("simulator", "operator", None)):
            write_private(state / name, create_key(keys, name, role, limit) + "\n")
        self._run(["uvicorn", "src.api.app:app", "--host", "127.0.0.1", "--port", url.rpartition(":")[2], "--no-access-log"], {
            **environment, KEYS_FILE: str(keys), "MACHINEGUARD_MLFLOW_STORE": str(state / "mlruns"),
            "MACHINEGUARD_MODEL_SELECTION_PATH": str(state / "run-id"),
            "MACHINEGUARD_PREDICTION_DB": str(state / "predictions.sqlite3"),
        })
        self._wait_for_api(url)
        self._run(["src.simulator", "--interval", SIMULATOR_INTERVAL], {
            **environment, "MACHINEGUARD_API_URL": url, CLIENT_KEY_FILE: str(state / "simulator"),
        })
        # The dashboard gets only the guest key, so nobody can store data through it.
        os.environ.pop(CLIENT_KEY_FILE, None)
        os.environ.update({
            "MACHINEGUARD_API_URL": url, GUEST_KEY_FILE: str(state / "guest"), PUBLIC_DOMAIN: "streamlit.app", SESSION_LIMIT: "1",
        })

    def _run(self, module: list[str], environment: dict[str, str]) -> None:
        self.processes.append(subprocess.Popen([sys.executable, "-m", *module], cwd=self.repository, env=environment))

    def _wait_for_api(self, url: str) -> None:
        deadline = monotonic() + API_TIMEOUT_SECONDS
        while monotonic() < deadline:
            if self.processes[0].poll() is not None:
                raise DemoError("The API ended during startup.")
            try:
                with urlopen(f"{url}/health", timeout=5):
                    return
            except (URLError, TimeoutError, ConnectionError):
                sleep(0.5)
        raise DemoError("The API did not become ready in time.")

    def stop(self) -> None:
        for process in self.processes:
            process.terminate()
        for process in self.processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        self.processes = []
        if self.state is not None:
            shutil.rmtree(self.state, ignore_errors=True)
            self.state = None
