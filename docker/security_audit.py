"""Audit the local release image and produce vulnerability and SBOM reports."""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


def summarize(report: dict, image_id: str, go_binary: bool = False) -> dict:
    if report.get("Metadata", {}).get("ImageID") != image_id:
        raise ValueError("The vulnerability report does not describe the requested local image.")
    results = report.get("Results") or []
    os_packages = sum(len(result.get("Packages") or []) for result in results if result.get("Class") == "os-pkgs")
    python_packages = sum(len(result.get("Packages") or []) for result in results if result.get("Type") == "python-pkg")
    go_modules = sum(len(result.get("Packages") or []) for result in results if result.get("Type") == "gobinary")
    if go_binary and not go_modules:
        raise ValueError("The image audit must cover the modules of the Go binary.")
    if not go_binary and (not os_packages or not python_packages):
        raise ValueError("The image audit must cover both OS and installed Python packages.")

    severity = Counter({name: 0 for name in ("UNKNOWN", "LOW", "MEDIUM", "HIGH", "CRITICAL")})
    critical = []
    high = {}
    for result in results:
        for vulnerability in result.get("Vulnerabilities") or []:
            level = vulnerability["Severity"].upper()
            severity[level] += 1
            if level == "HIGH":
                # One vulnerability is reported once per affected package, so group the rows by identifier.
                finding = high.setdefault(vulnerability["VulnerabilityID"], {
                    "id": vulnerability["VulnerabilityID"], "type": result["Type"], "packages": set(),
                    "fixed_versions": set(), "status": vulnerability.get("Status"),
                })
                finding["packages"].add(vulnerability["PkgName"])
                if (vulnerability.get("FixedVersion") or "").strip():
                    finding["fixed_versions"].add(vulnerability["FixedVersion"].strip())
            if level == "CRITICAL":
                critical.append({
                    "id": vulnerability["VulnerabilityID"],
                    "package": vulnerability["PkgName"],
                    "installed_version": vulnerability["InstalledVersion"],
                    "fixed_version": (vulnerability.get("FixedVersion") or "").strip(),
                    "type": result["Type"],
                    "status": vulnerability.get("Status"),
                })
    fixable_critical = [finding for finding in critical if finding["fixed_version"]]
    high_findings = [
        {**finding, "packages": sorted(finding["packages"]), "fixed_versions": sorted(finding["fixed_versions"])}
        for _, finding in sorted(high.items())
    ]
    return {
        "os_packages": os_packages,
        "python_packages": python_packages,
        "go_modules": go_modules,
        "findings_by_severity": dict(severity),
        "unique_high_vulnerabilities": len(high_findings),
        "fixable_high": [finding["id"] for finding in high_findings if finding["fixed_versions"]],
        "high_findings": high_findings,
        "critical_findings": critical,
        "fixable_critical": fixable_critical,
        "passed": not fixable_critical,
    }


def inspect_image(image: str) -> tuple[str, str]:
    config = json.loads(subprocess.check_output(("docker", "image", "inspect", image), text=True))[0]
    image_id = config["Id"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise ValueError("Docker did not return a valid image ID.")
    revision = (config["Config"].get("Labels") or {}).get("org.opencontainers.image.revision", "")
    expected_revision = os.getenv("GITHUB_SHA")
    if expected_revision and revision != expected_revision:
        raise ValueError("The local image does not match the CI checkout revision.")
    return image_id, revision


def audit(image: str, directory: Path, go_binary: bool = False) -> bool:
    image_id, revision = inspect_image(image)
    directory.mkdir(parents=True, exist_ok=False)
    findings = directory / "vulnerabilities.json"
    sbom = directory / "image-sbom.cdx.json"
    subprocess.run(
        (
            "trivy", "image", "--image-src", "docker", "--scanners", "vuln",
            "--list-all-pkgs", "--exit-code", "0", "--no-progress", "--timeout", "10m",
            "--format", "json", "--output", str(findings), image,
        ),
        check=True,
    )
    subprocess.run(("trivy", "convert", "--format", "cyclonedx", "--output", str(sbom), str(findings)), check=True)
    if inspect_image(image) != (image_id, revision):
        raise ValueError("The local image changed during the audit.")

    report = json.loads(findings.read_text(encoding="utf-8"))
    summary = summarize(report, image_id, go_binary)
    inventory = json.loads(sbom.read_text(encoding="utf-8"))
    if inventory.get("bomFormat") != "CycloneDX" or not inventory.get("components"):
        raise ValueError("The image SBOM is missing its component inventory.")

    summary.update({
        "image": image,
        "image_id": image_id,
        "source_revision": revision,
        "scanner": subprocess.check_output(("trivy", "--version"), text=True).strip(),
        "sbom_components": len(inventory["components"]),
    })
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary["passed"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Image already available in the local Docker Engine")
    parser.add_argument("output", type=Path, help="A new directory for the audit reports")
    parser.add_argument("--go-binary", action="store_true", help="Audit an image that holds only a Go binary")
    args = parser.parse_args()
    try:
        passed = audit(args.image, args.output, args.go_binary)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
    if not passed:
        sys.exit("Release blocked by a critical vulnerability with an available fix.")


if __name__ == "__main__":
    main()

