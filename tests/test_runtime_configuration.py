import re
import tomllib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
COMPOSE = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
SERVICES = COMPOSE["services"]
APPLICATION = {name: service for name, service in SERVICES.items() if service["image"] == COMPOSE["x-demo-image"]}


def test_only_the_https_proxy_publishes_ports_beyond_the_host():
    ports = {name: service["ports"] for name, service in SERVICES.items() if "ports" in service}
    assert {port.rpartition(":")[2] for port in ports.pop("proxy")} == {"80", "443"}
    assert set(ports) == {"dashboard", "staging-api", "canary-api", "prometheus", "grafana", "alertmanager"}
    assert all(port.startswith("127.0.0.1:") for published in ports.values() for port in published)


def test_application_services_run_with_restricted_privileges():
    assert set(APPLICATION) == {
        "prepare-model", "access-keys", "api", "dashboard", "staging-api", "canary-api", "production-api", "alert-webhook",
        "simulator",
    }
    for service in APPLICATION.values():
        assert service["cap_drop"] == ["ALL"]
        assert service["security_opt"] == ["no-new-privileges:true"]
        assert service["read_only"] is True and service["tmpfs"] == ["/tmp"]
        assert "privileged" not in service and "user" not in service


def test_checkout_mounts_are_read_only():
    mounts = [volume for service in SERVICES.values() for volume in service.get("volumes", []) if volume.startswith(".")]
    assert mounts and all(volume.endswith(":ro") for volume in mounts)


def test_image_runs_as_the_application_user_without_git():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.findall(r"^USER (\S+)$", dockerfile, re.MULTILINE) == ["machineguard"]
    assert dockerfile.rstrip().endswith("USER machineguard")
    installed = re.search(r"apt-get install -y --no-install-recommends (.+?) \\", dockerfile).group(1).split()
    assert installed == ["ca-certificates", "libgomp1"]


def test_dashboard_does_not_look_up_the_public_address_at_startup():
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["browser"]["serverAddress"] == "localhost"
    assert config["browser"]["gatherUsageStats"] is False
    assert "--browser.gatherUsageStats" in SERVICES["dashboard"]["command"]


def test_image_disables_mlflow_telemetry():
    assert "MLFLOW_DISABLE_TELEMETRY=true" in (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_api_services_hold_key_digests_and_only_clients_hold_keys():
    mounts = {name: set(service.get("volumes", [])) for name, service in SERVICES.items()}
    apis = {"api", "staging-api", "canary-api", "production-api"}
    assert {name for name in mounts if "api-keys:/access/api:ro" in mounts[name]} == apis
    assert {name for name in mounts if "client-keys:/access/clients:ro" in mounts[name]} == {
        "dashboard", "canary-api", "simulator"}
    assert {name for name in mounts if any(volume.startswith(("api-keys", "client-keys")) and not volume.endswith(":ro")
                                           for volume in mounts[name])} == {"access-keys"}
    for name in apis:
        # One switch turns the keys on for every service, and an empty value leaves them off.
        assert SERVICES[name]["environment"]["MACHINEGUARD_API_KEYS_FILE"] == (
            "${MACHINEGUARD_REQUIRE_API_KEYS:+/access/api/keys.json}")
        assert SERVICES[name]["environment"]["MACHINEGUARD_REQUESTS_PER_MINUTE"] == "${MACHINEGUARD_REQUESTS_PER_MINUTE:-600}"


def test_the_public_proxy_is_optional_and_reaches_only_the_dashboard():
    proxy = SERVICES["proxy"]
    assert proxy["profiles"] == ["public"] and proxy["read_only"] is True
    assert proxy["cap_drop"] == ["ALL"] and proxy["cap_add"] == ["NET_BIND_SERVICE"]
    assert proxy["security_opt"] == ["no-new-privileges:true"]
    assert proxy["networks"] == ["edge"]
    assert {name for name, service in SERVICES.items() if "edge" in service.get("networks", [])} == {"proxy", "dashboard"}
    # The image holds only the server, so it has no shell or operating system packages.
    assert proxy["build"] == "docker/caddy" and "MACHINEGUARD_PROXY_IMAGE" in proxy["image"]
    stages = re.findall(r"^FROM (\S+)", (ROOT / "docker" / "caddy" / "Dockerfile").read_text(encoding="utf-8"), re.MULTILINE)
    assert stages[-1] == "scratch"
    caddyfile = (ROOT / "docker" / "caddy" / "Caddyfile").read_text(encoding="utf-8")
    assert re.findall(r"reverse_proxy (\S+)", caddyfile) == ["dashboard:8501"]
    # The variable that serves the domain also turns on guest mode, so neither works without the other.
    for name in ("proxy", "dashboard"):
        assert SERVICES[name]["environment"]["MACHINEGUARD_PUBLIC_DOMAIN"] == "${MACHINEGUARD_PUBLIC_DOMAIN:-}"
