# Final system audit

This audit covers the application image, the runtime configuration, API input handling, serving parity with the saved artifacts, and API performance. The security review ran on 23 December 2026. Serving parity and performance were measured again on 24 December 2026 for the current classifier. Both used the locked dependencies.

## High vulnerability review

Trivy 0.77.0 reported 81 High rows and no Critical finding for the previous release image. Trivy lists one row for every affected package, so a single CVE can appear many times. A scan of the public base image, together with the Debian dependency tree of the packages added in the `Dockerfile`, attributes the rows as follows.

| Source | High rows | Unique CVEs | With a Debian fix |
| --- | ---: | ---: | ---: |
| `python:3.12-slim-trixie` base image | 53 | 16 | 0 |
| `git` and the 30 packages it required | 28 | 14 | 0 |
| `ca-certificates` and `libgomp1` | 0 | 0 | 0 |
| Locked Python packages | 0 | 0 | 0 |

One Perl CVE appears in both the base image and the `git` dependencies, so the previous image had 29 unique High CVEs.

The application used `git` only to read the source commit and to detect uncommitted changes during model preparation. `src/source_revision.py` now reads both with Dulwich, which was already locked for the DVC tooling. Tests compare its answers with the `git` executable for clean, modified, staged, deleted, renamed, untracked, ignored, and executable-bit changes, and for detached, packed, and shallow checkouts. Removing `git` therefore removes 28 High rows without changing the lineage checks. No finding is suppressed or ignored in the scanner.

### Remaining findings

The 16 remaining CVEs come from the base image and have no fixed Debian Trixie package at the time of the audit. The reachability notes describe how this project uses each component. They are an assessment of this configuration and do not replace the upstream fix.

| Component | CVEs | Reachability in MachineGuard |
| --- | --- | --- |
| util-linux (9 packages, 36 rows) | CVE-2026-76642, CVE-2026-78408, CVE-2026-78409, CVE-2026-78410 | Requires privileged `mount` or `nsenter` use. The application runs neither, drops all capabilities, and blocks privilege gain through setuid programs. |
| SQLite | CVE-2026-119373, CVE-2026-119374, CVE-2026-119379, CVE-2026-154739, CVE-2026-154740 | Python links this library. The flaws are in FTS5 and the session extension, which the project does not use. The API accepts no SQL and no database file. A crafted database could reach the library through a restored backup, so restore only backups from a trusted source. |
| SQLite shell | CVE-2026-119586 | Requires piping `.recover` output into the `sqlite3` command, which the image does not run. |
| ncurses (4 packages) | CVE-2025-69720 | Requires running `infocmp` on crafted input. The application does not run it. |
| glibc (2 packages) | CVE-2026-146838 | Requires the CP1255 or CP1258 character set. The application uses UTF-8. |
| systemd libraries (2 packages) | CVE-2026-16742 | Affects `systemd-homed`, which does not run in the container. |
| acl | CVE-2026-54369 | Requires a privileged process that handles paths controlled by an attacker. The application is not privileged. |
| dpkg | CVE-2026-91094 | Requires unpacking a crafted source package. This does not happen at runtime. |
| perl-base | CVE-2026-9538 | Requires reading a crafted archive with `Archive::Tar`. The application does not run Perl. |

The locked Python packages have one Medium finding, CVE-2026-137940 in Pillow 13.0.0, without a fixed release.

The CI audit summary now lists each High CVE once with its packages and available fixes. The release gate still blocks every Critical finding with an available fix.

## Runtime and input checks

| Area | Result |
| --- | --- |
| Published ports | Every published port binds to `127.0.0.1`. The benchmark API, the final production API, and the alert webhook are not published. |
| Container user | The application image runs as UID 10001. |
| Container privileges | **Changed.** Application services now drop all Linux capabilities, block privilege gain, and use a read-only root filesystem with a temporary `/tmp`. Source mounts are read-only. |
| Public address lookup | **Fixed.** At startup, the dashboard asked an external service for the public IP address of the host and wrote it to the log. A fixed browser address stops this. |
| MLflow telemetry | **Fixed in 1.0.0.** MLflow tried to send usage telemetry to an external service. The image disables it. |
| Request validation | 26 malformed prediction requests, including non-finite numbers, wrong types, unknown fields, oversized integers, deep nesting, and a 1 MiB string, returned HTTP 400 or 422. Responses contained no traceback or file path, and the API stayed healthy. |
| History and feedback routes | Out-of-range pages, an SQL fragment as a prediction ID, unknown paths, and unsupported methods returned HTTP 404, 405, or 422. |
| Log content | The API logs request paths and statuses. It does not log machine readings or prediction values. |

This audit found no authentication, rate limit, or request size limit. The development version after 1.0 adds [API keys, roles, and request limits](../docs/API_SECURITY.md). HTTPS and a dashboard login still have to be added in front of the services before they are exposed to a network.

The checks add about 0.1 ms to a prediction. Three alternating rounds of 300 sequential `/predict` requests per setup on the same machine gave these results.

| Setup | p50 | p95 |
| --- | ---: | ---: |
| Before the checks | 11.4 ms | 15.2 ms |
| Limits only | 11.5 ms | 15.1 ms |
| Limits and API keys | 11.6 ms | 14.9 ms |

## Serving parity

`src/audit_serving.py` starts the API, sends all 1,500 AI4I validation rows to `/analyze` and `/predict`, and compares each response with the saved artifacts.

| Check | Result |
| --- | --- |
| Validation observations | 1,500 |
| Failure alerts | 62, identical decisions |
| Anomaly flags | 22, identical decisions |
| Largest failure score difference | 0.0 |
| Largest anomaly score difference | 0.0 |
| Explanations | All 1,500 reconstruct the served margin and failure probability |
| Model and detector identity | Matches the audited runs in every response |
| Batch route | All 1,500 results equal the single responses exactly |

The command exits with an error if one response differs. Pull request CI repeats this comparison.

## Performance

The measurements below come from one run on an otherwise idle cloud container with 4 logical CPUs (Intel Xeon at 2.30 GHz), 16 GB of memory, and Python 3.12.3. The API ran outside Docker as a single Uvicorn process. The client ran on the same machine and shared its CPUs.

| Metric | `/predict` | `/analyze` |
| --- | ---: | ---: |
| Sequential latency, p50 | 9.6 ms | 28.8 ms |
| Sequential latency, p95 | 14.0 ms | 40.1 ms |
| Sequential latency, p99 | 16.3 ms | 45.8 ms |
| Throughput with 8 parallel clients | 73.3 requests/s | 16.5 requests/s |

Latency covers 500 sequential requests per route after 50 warm-up requests. Throughput covers all 1,500 validation rows. The API started in 4.4 seconds. Its resident memory was 356 MiB after startup and 363 MiB after the load.

`/predict` was slower with 8 parallel clients than its sequential latency would suggest. Scoring one observation is mostly Python work, so parallel threads in a single process compete for the interpreter. In a separate profile, the Isolation Forest took the largest share of `/analyze`. Additional API processes would be the first option for higher throughput, and the shared SQLite prediction history would need a review first.

### Batch analysis

`POST /analyze/batch` was measured in a later run on the same type of machine, together with single requests.

| Work | Time |
| --- | ---: |
| One batch of 500 rows, median of 5 | 34 ms |
| One `/analyze` request, p50 | 34 ms |
| 500 `/analyze` requests from 8 clients, calculated from 16.6 requests/s | 30 s |

A batch passes through each model once and has no history write by default. Almost all the time of a single request is a fixed cost that the rows of a batch share.

These numbers describe a small shared machine and vary between runs. They are not a release gate.

## Reproduce the audit

Restore the dataset, record a verified run, and prepare the detector as described in the [experiment guide](../docs/EXPERIMENT_TRACKING.md) and the [inference guide](../docs/INFERENCE_API.md). Then run the command with the recorded run ID.

```bash
python -m src.audit_serving --run-id YOUR_RUN_ID --samples 500
```

The [image security audit](../docs/SECURITY_AUDIT.md) describes the vulnerability scan. The Compose lifecycle checks run with `docker/smoke.sh`, `docker/registry_smoke.sh`, `docker/staging_smoke.sh`, and `docker/release_smoke.sh`.
