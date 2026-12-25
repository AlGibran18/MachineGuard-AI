# Publish the dashboard online

The `public` profile puts the dashboard on the internet behind HTTPS. Visitors use it as guests without an account. Only the owner, who signs in, can store data. Everything here is off by default, so local use does not change.

This guide needs a server of your own. A demo for guests only can run [for free without one](FREE_HOSTING.md).

```mermaid
flowchart LR
    visitor["Visitor"] -- HTTPS --> proxy["Caddy proxy"]
    proxy --> dashboard["Dashboard"]
    dashboard -- "guest key" --> api["FastAPI"]
    dashboard -- "operator key,<br/>owner only" --> api
    simulator["Simulator"] --> api
```

## What each person can do

| Action | Guest | Owner |
| --- | --- | --- |
| Open every page and follow the live machines | Yes | Yes |
| Analyze readings and download the results | Yes, without saving | Yes |
| Analyze a CSV file | Up to 100 rows, without saving | Up to 500 rows, saving is optional |
| Record outcomes | No | Yes |
| Promote or roll back a model | No | No, only through the reviewed command line |

The API enforces these limits, not only the pages. The dashboard sends guest requests with a separate `guest` key that the API never lets store data. Each visitor address has 240 API requests per minute. Without a guest key, a public dashboard shows guests an error and does not fall back to the operator key.

Only the proxy listens on public ports. It shares a network with the dashboard alone, so it cannot reach the API. The API has no published port, and the ports of Grafana, Prometheus, and the dashboard stay on the loopback interface.

## Before you start

- A Linux server (`amd64`) with Docker Engine, Compose v2, Git, and Python 3.12. The [measurements](#measured-load) help to choose a size.
- Ports 80 and 443 open in the firewall. Keep every other port except SSH closed.
- A domain or subdomain with an `A` record for the server. Leave out an `AAAA` record, because Docker would then hide the addresses of IPv6 visitors and they would share one request limit.
- An OpenID Connect client for the owner login. The next step uses Google. Skip it to run the demo with guests only.

## 1. Create the owner login

In the [Google Cloud console](https://console.cloud.google.com/auth/clients), create an OAuth client of the type **Web application**. Add `https://DOMAIN/oauth2callback` as its authorized redirect URI.

Create the secrets file on the server, outside the repository:

```bash
install -d -m 700 ~/machineguard-secrets
nano ~/machineguard-secrets/secrets.toml
chmod 644 ~/machineguard-secrets/secrets.toml
```

```toml
[auth]
redirect_uri = "https://DOMAIN/oauth2callback"
cookie_secret = "RANDOM_VALUE"
client_id = "CLIENT_ID"
client_secret = "CLIENT_SECRET"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"

[owner]
emails = ["OWNER_EMAIL"]
```

Generate the random value with `openssl rand -hex 32`. The container user must be able to read the file, and the private directory keeps other users of the server away from it. Other accounts can sign in, but they stay guests. The address must also be verified by the login provider.

## 2. Configure the server

Check out the commit of the image and create a `.env` file in the repository root. Git ignores it.

```text
MACHINEGUARD_IMAGE=ghcr.io/algibran18/machineguard-ai@sha256:REPLACE_WITH_DIGEST
MACHINEGUARD_PROXY_IMAGE=ghcr.io/algibran18/machineguard-ai@sha256:REPLACE_WITH_PROXY_DIGEST
MACHINEGUARD_PUBLIC_DOMAIN=DOMAIN
MACHINEGUARD_REQUIRE_API_KEYS=1
MACHINEGUARD_DASHBOARD_SECRETS=/home/USER/machineguard-secrets/secrets.toml
MACHINEGUARD_RESTART=unless-stopped
```

`MACHINEGUARD_PUBLIC_DOMAIN` turns on guest mode and tells the proxy which domain to serve. `MACHINEGUARD_RESTART` brings the services back after a reboot.

The run summary of the release workflow lists both digests: the application image in the `publish-image` job and the proxy image in the `publish-proxy` job. Use two images from the same commit.

Pull the images and create one key for each client:

```bash
docker pull 'ghcr.io/algibran18/machineguard-ai@sha256:REPLACE_WITH_DIGEST'
docker pull 'ghcr.io/algibran18/machineguard-ai@sha256:REPLACE_WITH_PROXY_DIGEST'
docker compose run --rm access-keys create dashboard --role operator --client dashboard
docker compose run --rm access-keys create guest --role guest --client guest --requests-per-minute 6000
docker compose run --rm access-keys create simulator --role operator --client simulator
```

## 3. Start the demo

```bash
bash docker/run_demo.sh 'ghcr.io/algibran18/machineguard-ai@sha256:REPLACE_WITH_DIGEST'
docker compose --profile public --profile simulator up --no-build --no-deps --detach proxy simulator
```

Add `--monitoring` to the first command for the traffic charts on **Model Monitoring**. Caddy requests the certificate on the first start, which needs the DNS record and port 80. Then open `https://DOMAIN` in a private window and check that it shows **Guest mode**.

## The proxy image

The proxy is Caddy 2.11.9 with the same modules as the official image, built from [`docker/caddy`](../docker/caddy). A scan on 24 December 2026 found 13 High vulnerabilities in the official `caddy:2.11.9-alpine` image, and 12 of them had a fix. This build uses a newer Go release and newer dependencies, and it contains only the server and the public root certificates. It has no shell and no operating system packages.

One High finding remains without a fix: CVE-2026-116587 in `go-jose` v3. Caddy includes this library for its internal certificate authority, which issues certificates for local names such as `demo.localhost`. A site with a public domain gets its certificate from a public authority.

To update a dependency, change `docker/caddy/go.mod`, run `go mod tidy` in that directory, and rebuild with `docker compose build proxy`. CI audits the image and runs the public dashboard check with it.

## Update, back up, and stop

| Task | Steps |
| --- | --- |
| Update | Check out the new commit, change both digests in `.env`, pull both images, and repeat step 3 |
| Roll back a release | Follow the [release rollback](GHCR.md#upgrade-and-rollback), restore both digests in `.env`, and repeat the second command of step 3 |
| Back up | `python3 docker/recovery.py backup backups/machineguard-release.zip` |
| Read the logs | `docker compose --profile public logs proxy dashboard` |
| Take the site offline | `docker compose --profile public stop proxy` |
| Stop everything and keep the data | `docker compose --profile public --profile simulator --profile monitoring down` |

Backups do not contain keys, certificates, or the secrets file.

## Measured load

One dashboard container on 4 shared CPUs served simulated viewers of **Live Machines**, which refreshes every 5 seconds:

| Viewers | Median refresh | 95th percentile |
| ---: | ---: | ---: |
| 20 | 130 ms | 807 ms |
| 50 | 353 to 523 ms | 776 to 1,706 ms |

With 50 viewers, the API, dashboard, proxy, and simulator together used about 0.5 GB of memory. The monitoring services add about 0.4 GB. A server with 2 GB can run the demo, and 4 GB leaves room for model preparation and updates. The dashboard used up to one CPU, which is the limit of its single process.

## Limits of this design

- The demo runs on one server without redundancy. An update interrupts it briefly.
- Visitors behind one address, such as an office, share one request limit.
- The proxy does not stop a distributed flood. Use the protection of the hosting provider for that.
- All data on the site is synthetic or simulated. Do not upload real operating data to a public demo.

`docker/public_smoke.sh` checks HTTPS, the redirect, security headers, guest rules, the visitor limit, and the private services against running containers. CI runs it for every pull request.
