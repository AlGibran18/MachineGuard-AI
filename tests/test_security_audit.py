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
    high = {"Severity": "HIGH", "VulnerabilityID": "TEST-3", "PkgName": "library", "FixedVersion": "1.1"}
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


def test_audit_groups_high_findings_by_vulnerability():
    rows = [
        {"Severity": "HIGH", "VulnerabilityID": "TEST-5", "PkgName": "second", "Status": "affected"},
        {"Severity": "HIGH", "VulnerabilityID": "TEST-5", "PkgName": "first", "Status": "affected"},
        {"Severity": "HIGH", "VulnerabilityID": "TEST-4", "PkgName": "fixed", "FixedVersion": "2.0", "Status": "fixed"},
    ]
    report = AUDIT["summarize"](report_with(*rows), IMAGE_ID)
    assert report["findings_by_severity"]["HIGH"] == 3
    assert report["unique_high_vulnerabilities"] == 2
    assert report["fixable_high"] == ["TEST-4"]
    assert report["high_findings"] == [
        {"id": "TEST-4", "type": "python-pkg", "packages": ["fixed"], "fixed_versions": ["2.0"], "status": "fixed"},
        {"id": "TEST-5", "type": "python-pkg", "packages": ["first", "second"], "fixed_versions": [], "status": "affected"},
    ]
    assert report["passed"] is True


def test_audit_requires_matching_image_and_both_package_ecosystems():
    report = report_with()
    with pytest.raises(ValueError, match="requested local image"):
        AUDIT["summarize"](report, "sha256:" + "b" * 64)
    assert AUDIT["summarize"](report, IMAGE_ID)["passed"] is True
    report["Results"].pop()
    with pytest.raises(ValueError, match="both OS and installed Python packages"):
        AUDIT["summarize"](report, IMAGE_ID)



def test_audit_of_a_go_image_requires_its_modules():
    modules = {"Class": "lang-pkgs", "Type": "gobinary", "Packages": [{"Name": "stdlib"}, {"Name": "example"}]}
    report = {"Metadata": {"ImageID": IMAGE_ID}, "Results": [modules]}
    assert AUDIT["summarize"](report, IMAGE_ID, go_binary=True)["go_modules"] == 2
    with pytest.raises(ValueError, match="both OS and installed Python packages"):
        AUDIT["summarize"](report, IMAGE_ID)
    with pytest.raises(ValueError, match="modules of the Go binary"):
        AUDIT["summarize"](report_with(), IMAGE_ID, go_binary=True)
