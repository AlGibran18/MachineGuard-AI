"""Send simulated machine readings to the MachineGuard API. The readings are synthetic and have no recorded outcomes."""

import argparse
import logging
import os
import random
import signal
from collections import Counter
from dataclasses import dataclass, field
from threading import Event

import httpx

from src.access_keys import client_headers


SCENARIOS = {"normal": "Normal", "tool-wear": "Tool-wear", "overheating": "Overheating"}
MIXED = ("normal", "tool-wear", "overheating", "normal")
CYCLE = 48
MAX_MACHINES = 12
TIMEOUT_SECONDS = 10.0
logger = logging.getLogger("machineguard.simulator")


@dataclass
class Machine:
    """One virtual machine that repeats a cycle of readings. Overheating and wear start again after maintenance."""

    name: str
    scenario: str
    step: int = 0
    noise: random.Random = field(default_factory=random.Random)

    def readings(self) -> dict:
        """Return the current readings. The degradation rises from zero to one during a cycle."""
        progress = (self.step % CYCLE) / (CYCLE - 1)
        air, difference, speed, torque, wear = 300.0, 10.0, 1500, 40.0, 20 + 2 * (self.step % CYCLE)
        machine_type = "M"
        if self.scenario == "tool-wear":
            # Torque rises slightly as the edge becomes blunt.
            machine_type, speed, torque, wear = "L", 1420, 46 + 6 * progress, 100 + round(150 * progress)
        elif self.scenario == "overheating":
            # The process cools down less, while friction lowers the speed and raises the torque.
            heat = min(1.0, max(0.0, (progress - 0.25) / 0.6))
            air, difference = 300 + 8 * heat, 10 - 3 * heat
            speed, torque, wear = round(1400 - 180 * heat), 44 + 20 * heat, 20 + (self.step % CYCLE)
        air += self.noise.gauss(0, 0.15)
        return {
            "machine_type": machine_type, "air_temperature_k": round(air, 1),
            "process_temperature_k": round(air + difference + self.noise.gauss(0, 0.05), 1),
            "rotational_speed_rpm": speed + round(self.noise.gauss(0, 8)),
            "torque_nm": round(torque + self.noise.gauss(0, 0.6), 1), "tool_wear_min": wear,
        }


def create_machines(scenario: str, count: int, seed: int) -> list[Machine]:
    """Number the machines of each kind and start them at different points of the cycle."""
    kinds = [MIXED[index % len(MIXED)] if scenario == "mixed" else scenario for index in range(count)]
    numbers, machines = Counter(), []
    for index, kind in enumerate(kinds):
        numbers[kind] += 1
        name = f"{SCENARIOS[kind]}-{numbers[kind]:02d}"
        machines.append(Machine(name, kind, index * CYCLE // (2 * count), random.Random(f"{seed}-{name}")))
    return machines


def send(client: httpx.Client, machine: Machine) -> str | None:
    """Send the current readings and return the reason when the API did not accept them."""
    try:
        # The key is read for every request, so a rotated key works without a restart.
        response = client.post(
            "/analyze", params={"source": "simulator", "machine_id": machine.name}, json=machine.readings(),
            headers=client_headers(),
        )
    except (OSError, ValueError):
        return "The API key could not be read."
    except httpx.RequestError as error:
        return f"The API is unreachable ({type(error).__name__})."
    if response.is_success:
        machine.step += 1
        return None
    return f"The API returned HTTP {response.status_code}."


def run(client: httpx.Client, machines: list[Machine], interval: float, stop: Event, rounds: int | None = None) -> None:
    """Send one reading per machine and interval. Log each change of state once instead of every failed attempt."""
    problem, count = None, 0
    while not stop.is_set() and (rounds is None or count < rounds):
        results = [send(client, machine) for machine in machines]
        current = next((item for item in results if item), None)
        if current and current != problem:
            logger.warning("%s The simulator tries again every %g seconds.", current, interval)
        elif problem and not current:
            logger.info("The API accepts readings again.")
        problem, count = current, count + 1
        if rounds is None or count < rounds:
            stop.wait(interval)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=[*SCENARIOS, "mixed"], default="mixed")
    parser.add_argument("--machines", type=int, default=4, help=f"Number of virtual machines, up to {MAX_MACHINES}")
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between two readings of one machine")
    parser.add_argument("--seed", type=int, default=42, help="Seed of the sensor noise")
    parser.add_argument("--url", default=os.getenv("MACHINEGUARD_API_URL", "http://127.0.0.1:8000"))
    args = parser.parse_args()
    if not 1 <= args.machines <= MAX_MACHINES:
        parser.error(f"Use between 1 and {MAX_MACHINES} machines.")
    if not 1 <= args.interval <= 3600:
        parser.error("Use an interval between 1 and 3600 seconds.")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    stop = Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: stop.set())
    machines = create_machines(args.scenario, args.machines, args.seed)
    logger.info("Simulating %s every %g seconds.", ", ".join(machine.name for machine in machines), args.interval)
    with httpx.Client(base_url=args.url, timeout=TIMEOUT_SECONDS) as client:
        run(client, machines, args.interval, stop)
    logger.info("The simulator stopped.")


if __name__ == "__main__":
    main()
