import json
import runpy
from pathlib import Path
from unittest.mock import patch

import pytest


VERIFY = runpy.run_path(str(Path(__file__).resolve().parents[1] / "docker" / "verify_attestations.py"))
IMAGE = VERIFY["IMAGE_REPOSITORY"] + "@sha256:" + "a" * 64
REVISION = "b" * 40
REF = "refs/heads/main"
SBOM = {"bomFormat": "CycloneDX", "components": [{"name": "numpy"}]}
SUBJECT = {"name": VERIFY["IMAGE_REPOSITORY"], "digest": {"sha256": "a" * 64}}


def response(predicate, subject=SUBJECT):
    return json.dumps([{"verificationResult": {"statement": {"subject": [subject], "predicate": predicate}}}])


@pytest.mark.parametrize("from_registry", [False, True])
def test_both_attestations_use_expected_identity_and_digest(from_registry):
    with patch("subprocess.check_output", side_effect=[response({}), response(SBOM)]) as cli:
        VERIFY["verify"](IMAGE, REVISION, REF, from_registry, SBOM)
    assert cli.call_count == 2
    for call, predicate_type in zip(cli.call_args_list, (VERIFY["PROVENANCE"], VERIFY["CYCLONEDX"])):
        assert call.args[0] == [
            "gh", "attestation", "verify", f"oci://{IMAGE}",
            "--repo", VERIFY["REPOSITORY"], "--signer-workflow", VERIFY["WORKFLOW"],
            "--source-ref", REF, "--source-digest", REVISION,
            "--deny-self-hosted-runners", "--format", "json",
            *(["--bundle-from-oci"] if from_registry else []), "--predicate-type", predicate_type,
        ]


@pytest.mark.parametrize("image", [VERIFY["IMAGE_REPOSITORY"] + ":latest", "ghcr.io/other/image@sha256:" + "a" * 64])
def test_mutable_tags_and_foreign_images_are_rejected(image):
    with patch("subprocess.check_output") as cli, pytest.raises(ValueError, match="digest reference"):
        VERIFY["verify"](image, REVISION, REF, False)
    cli.assert_not_called()


def test_wrong_subject_and_different_sbom_are_rejected():
    different = {"name": VERIFY["IMAGE_REPOSITORY"], "digest": {"sha256": "c" * 64}}
    with patch("subprocess.check_output", return_value=response({}, different)), pytest.raises(ValueError, match="names this image and digest"):
        VERIFY["verify"](IMAGE, REVISION, REF, False)
    with patch("subprocess.check_output", side_effect=[response({}), response(SBOM)]), pytest.raises(ValueError, match="differs from the audit SBOM"):
        VERIFY["verify"](IMAGE, REVISION, REF, False, {"bomFormat": "CycloneDX", "components": [{"name": "scipy"}]})
