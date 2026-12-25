# Host the demo for free

[Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud) runs the public demo without a server or a domain. It starts a single process, so `src/dashboard/streamlit_app.py` prepares the model, starts the API and the simulator inside the same container, and then shows the regular dashboard. The demo of this repository is at [machineguard-algibran.streamlit.app](https://machineguard-algibran.streamlit.app).

```mermaid
flowchart LR
    visitor["Visitor"] -- HTTPS --> dashboard["Dashboard"]
    subgraph app["One Community Cloud app"]
        dashboard -- "guest key" --> api["FastAPI, loopback only"]
        simulator["Simulator"] -- "operator key" --> api
    end
```

## Deploy

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with the GitHub account that owns the repository.
2. Select **Create app**, then **Deploy a public app from GitHub**.
3. Enter the repository, the branch `main`, and the file path `src/dashboard/streamlit_app.py`. Choose a subdomain.
4. Under **Advanced settings**, select Python 3.12. Leave the secrets empty.
5. Select **Deploy**.

The first visit installs the packages, downloads the dataset, and trains the model. Later visitors open the running app.

## What visitors can do

Every visitor is a guest. They can open all pages, analyze readings, and analyze a CSV file with up to 100 rows. The dashboard has only a guest key, and the API refuses to store anything for it. The keys are created at every start and never leave the container. The API listens on the loopback interface.

Each browser session has 240 API requests per minute. A hosted app cannot rely on the address of a visitor, so opening a new session starts a new allowance. All guests together have 3,000 requests per minute.

## Updates and restarts

- A push to `main` updates the app. The demo compares the commit on the next visit, prepares the model again, and restarts its services. If a page looks wrong after an update, select **Reboot app** in the app menu.
- The app starts its services again when one of them stops.
- An app without visitors for 12 hours goes to sleep. Anyone can wake it from the page, and the model is then trained again.

## Measured start

The check below ran on Debian 11 with one CPU and 2.7 GB of memory:

| Measurement | Result |
| --- | ---: |
| First visitor waits for the dashboard | 41 s |
| Next visitor waits for the dashboard | 0.6 s |
| Memory with the demo running | 443 MB |

Community Cloud guarantees each app only a small part of a CPU, so a start can take longer there. With a limit of 0.2 CPU, the first visitor waited 260 s, and a page change took 4 s.

## Limits

- The prediction history is temporary. It starts empty after every restart, and the simulator fills it again.
- A start needs the UCI archive to download the dataset. If the archive is unavailable, the page asks the visitor to try again.
- Staging, canary, production, Prometheus, and Grafana need Docker Compose. The dashboard marks them as not configured.
- Community Cloud can change its limits at any time.
- To save results and record outcomes online, use [your own server](ONLINE_DEMO.md).

`docker/hosted_smoke.sh` installs the packages on the same Debian release, starts the demo with the same memory limit, and checks the guest rules, every page, the simulator, and the recovery of a stopped API. CI runs it for every pull request.
