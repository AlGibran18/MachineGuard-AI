# Release security audit and SBOM

MachineGuard audits the shared application image used by the preparation job, FastAPI, and Streamlit. Trivy inspects the installed operating system and Python packages. The audit records all reported vulnerability severities and produces a CycloneDX Software Bill of Materials (SBOM), an inventory of the image components and versions.

## CI integration

The PR workflow audits the local digest-pinned candidate image before running the Compose and recovery checks. The publication workflow audits the tested local release image before pushing it to GHCR. Its fresh verification runner checks the pulled image's source revision and image ID against the tested build. Trivy is pinned to version 0.77.0 and the CI actions are referenced by commit SHA.

The proxy image of the [online demo](ONLINE_DEMO.md#the-proxy-image) has its own audit in the `access-smoke` and `publish-proxy` jobs. It contains a single Go binary, so `--go-binary` requires coverage of the modules in that binary. The same rule for critical findings applies.

For the application image, the gate requires both OS and Python package coverage, an image-linked vulnerability report, a populated CycloneDX SBOM, and zero critical findings with an available fixed version. All severity levels, including unresolved findings, remain in the JSON report for review.

## Audit evidence

Download the `security-candidate-<commit>` or `security-release-<commit>` artifact from the GitHub Actions run. The proxy reports are in `security-proxy-candidate-<commit>` and `security-proxy-release-<commit>`. GitHub Actions uploads the available reports even when a completed audit fails the release gate.

| File | Contents |
| --- | --- |
| `vulnerabilities.json` | Trivy package inventory and reported vulnerabilities |
| `image-sbom.cdx.json` | CycloneDX inventory derived from the same scan |
| `summary.json` | Image ID, source revision, scanner information, component counts, severity counts, each High vulnerability with its affected packages and available fixes, all critical findings, and the subset with available fixes |
| `published-image.txt` | GHCR digest reference, added for a successful publication |
| `provenance.sigstore.json` | Signed build provenance bundle for the published digest |
| `sbom.sigstore.json` | Signed CycloneDX SBOM bundle for the same digest |

The release workflow signs the audited SBOM after checking the published manifest's configuration digest against the audited image ID. See [artifact provenance and verification](ARTIFACT_PROVENANCE.md).

For a fixable critical finding, check the advisory and the reported installed and fixed versions. Update the affected component and rebuild the image, then repeat the audit and regression tests before publication. The report reflects vulnerability information available to the scanner when the audit runs.

## Initial base image review

The initial Debian Bookworm candidate reported two critical operating system findings. Debian lists the Bookworm SQLite package as affected by [CVE-2025-7458](https://security-tracker.debian.org/tracker/CVE-2025-7458) and lists a fixed package in Trixie. For [CVE-2023-45853](https://security-tracker.debian.org/tracker/CVE-2023-45853), Debian explains that the vulnerable MiniZip code is excluded from the Bookworm zlib binary build. The application image uses Python 3.12 on Debian Trixie to address the affected SQLite package. Every candidate and release is scanned after rebuilding, and all critical findings remain visible in the audit summary regardless of fix availability.

## High findings

Trivy counts one finding for every affected package. The summary therefore also reports `unique_high_vulnerabilities`, `fixable_high`, and `high_findings`, which groups the rows by vulnerability. High findings do not block a release. Review `fixable_high` first, because those findings can be resolved with a package update.

The image does not install `git`. Model preparation reads the source commit and working tree state with Dulwich, which removes `git` and the 30 packages it required. The [final system audit](../reports/SYSTEM_AUDIT.md) lists the remaining High vulnerabilities and their reachability in this project.

## Container restrictions

Application services in `compose.yaml` run as a non-root user without Linux capabilities. They cannot gain privileges, and their root filesystem is read-only. They write to the model volume and a temporary `/tmp`. The published ports bind to `127.0.0.1`. API keys are optional and off by default. Turn them on and add HTTPS before you expose an API. [API security](API_SECURITY.md)

## Local audit

Use Docker Engine, Python 3.12, and [Trivy 0.77.0](https://github.com/aquasecurity/trivy/releases/tag/v0.77.0).

```bash
docker build -t machineguard-audit:local .
python3 docker/security_audit.py machineguard-audit:local security-audit
docker build -t machineguard-proxy-audit:local docker/caddy
python3 docker/security_audit.py machineguard-proxy-audit:local proxy-audit --go-binary
```

Choose a new output directory for each audit. Review `summary.json` and the detailed vulnerability report. The scanner's nonzero exit on an incomplete audit or a fixable critical finding makes the release job fail.

The [Trivy image documentation](https://trivy.dev/docs/latest/target/container_image/) and [SBOM documentation](https://trivy.dev/docs/latest/supply-chain/sbom/) describe the scanner and inventory formats.
