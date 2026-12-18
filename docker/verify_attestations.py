"""Verify MachineGuard image provenance and its signed CycloneDX inventory."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


REPOSITORY = "AlGibran18/MachineGuard-AI"
IMAGE_REPOSITORY = "ghcr.io/algibran18/machineguard-ai"
WORKFLOW = f"{REPOSITORY}/.github/workflows/tests.yml"
PROVENANCE = "https://slsa.dev/provenance/v1"
CYCLONEDX = "https://cyclonedx.org/bom"


def verify(image: str, revision: str, source_ref: str, from_registry: bool, sbom: dict | None = None) -> None:
    if not re.fullmatch(re.escape(IMAGE_REPOSITORY) + r"@sha256:[0-9a-f]{64}", image):
        raise ValueError("Use the MachineGuard GHCR image's full SHA-256 digest reference.")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Provide the full expected Git commit SHA.")
    if not source_ref.startswith("refs/heads/") or source_ref == "refs/heads/":
        raise ValueError("Provide the full expected source branch ref.")

    command = [
        "gh", "attestation", "verify", f"oci://{image}",
        "--repo", REPOSITORY, "--signer-workflow", WORKFLOW,
        "--source-ref", source_ref, "--source-digest", revision,
        "--deny-self-hosted-runners", "--format", "json",
    ]
    if from_registry:
        command.append("--bundle-from-oci")

    subject = {"name": IMAGE_REPOSITORY, "digest": {"sha256": image.rsplit(":", 1)[1]}}
    for predicate_type in (PROVENANCE, CYCLONEDX):
        output = subprocess.check_output([*command, "--predicate-type", predicate_type], text=True)
        statements = [entry["verificationResult"]["statement"] for entry in json.loads(output)]
        statements = [statement for statement in statements if subject in statement["subject"]]
        if not statements:
            raise ValueError(f"No verified {predicate_type} attestation names this image and digest.")
        if predicate_type == CYCLONEDX:
            inventories = [statement["predicate"] for statement in statements]
            if not any(
                inventory.get("bomFormat") == "CycloneDX" and inventory.get("components")
                and (sbom is None or inventory == sbom)
                for inventory in inventories
            ):
                raise ValueError("The verified CycloneDX inventory is missing or differs from the audit SBOM.")
        print(f"Verified {predicate_type} for {image}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Full GHCR digest reference")
    parser.add_argument("revision", help="Expected full Git commit SHA")
    parser.add_argument("--source-ref", default="refs/heads/main", help="Expected Git branch ref")
    parser.add_argument("--from-registry", action="store_true", help="Fetch signed bundles from GHCR")
    parser.add_argument("--sbom", type=Path, help="Compare the signed inventory with the original audit SBOM")
    args = parser.parse_args()
    try:
        sbom = json.loads(args.sbom.read_text(encoding="utf-8")) if args.sbom else None
        verify(args.image, args.revision, args.source_ref, args.from_registry, sbom)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
