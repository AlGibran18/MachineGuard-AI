import runpy
from pathlib import Path

import pytest


AUDIT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "docker" / "security_audit.py"))
IMAGE_ID = "sha256:" + "a" * 64


def report_with(*vulnerabilities):
    return {
        "Metadata": {"ImageID": IMAGE_ID},
        "Results": [
            {"Class": "os-pkgs", "Type": "debian", "Packages": [{"Name": "libc6"}]},
            {
                "Class": "lang-pkgs", "Type": "python-pkg", "Packages": [{"Name": "numpy"}],
                "Vulnerabilities": list(vulnerabilities),
            },
        ],
    }


def test_audit_policy_reports_all_findings_and_blocks_fixable_critical():
    high = {"Severity": "HIGH", "FixedVersion": "1.1"}
    unfixed = {
        "Severity": "CRITICAL", "VulnerabilityID": "TEST-2", "PkgName": "unfixed",
        "InstalledVersion": "2.0", "Status": "affected",
    }
    fixable = {
        "Severity": "CRITICAL", "VulnerabilityID": "TEST-1", "PkgName": "example",
        "InstalledVersion": "1.0", "FixedVersion": "1.1",
    }
    report = AUDIT["summarize"](report_with(high, unfixed, fixable), IMAGE_ID)
    assert report["findings_by_severity"]["HIGH"] == 1
    assert report["findings_by_severity"]["CRITICAL"] == 2
    assert report["fixable_critical"] == [{
        "id": "TEST-1", "package": "example", "installed_version": "1.0",
        "fixed_version": "1.1", "type": "python-pkg", "status": None,
    }]
    assert report["critical_findings"] == [{
        "id": "TEST-2", "package": "unfixed", "installed_version": "2.0",
        "fixed_version": "", "type": "python-pkg", "status": "affected",
    }, *report["fixable_critical"]]
    assert report["passed"] is False
    assert AUDIT["summarize"](report_with(high, unfixed), IMAGE_ID)["passed"] is True


def test_audit_requires_matching_image_and_both_package_ecosystems():
    report = report_with()
    with pytest.raises(ValueError, match="requested local image"):
        AUDIT["summarize"](report, "sha256:" + "b" * 64)
    assert AUDIT["summarize"](report, IMAGE_ID)["passed"] is True
    report["Results"].pop()
    with pytest.raises(ValueError, match="both OS and installed Python packages"):
        AUDIT["summarize"](report, IMAGE_ID)

