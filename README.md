# Airline Passenger Satisfaction Prediction — Group 1, Team 22

MSc Machine Learning project: predict `Satisfaction` (129,880 × 24 CSV) with a leak-free scikit-learn pipeline.

**Team**
- Alisher Toxanbayev (26MD0376) — Feature Engineer
- Arsen Zhexenbiyev (22MD0361) — Modelling & Deployment Lead
- Kamila Muzanbekova (26MD0368) — Report Lead

## Folder structure
```text
ML-project/
├── data/raw/airline_passenger_satisfaction.csv   # read-only raw data
├── docs/          # spec, Week 1 proposal, Week 2–3 guides, Week 2 report
├── notebooks/     # Team22_Week2_FeatureEngineering.ipynb, Team22_Week3_Modelling.ipynb (submissions), 01_eda_exploration.ipynb
├── src/airline_fe/  # config, custom transformers, pipeline, evaluation and modelling helpers
├── reports/       # figures/ and week2_cv_log.csv (generated)
├── models/        # serialized .joblib pipelines (Weeks 3–4)
├── app/           # Streamlit app (Week 4)
├── deploy/Caddyfile                 # HTTPS reverse proxy config (Docker deployment)
├── Dockerfile, .dockerignore        # app image
├── docker-compose.yml               # app + Caddy on a server with a domain
└── .env.domain                      # template for .env (DOMAIN=...)
```

## Setup
Python 3.14 (Anaconda base kernel recommended):
```bash
pip install -r requirements.txt
```

## Run the Week 2 notebook
```bash
jupyter notebook notebooks/Team22_Week2_FeatureEngineering.ipynb
```
Then **Kernel → Restart & Run All** (~20 min on a laptop). Cell 1 resolves the repo root, so it runs from the repo root or `notebooks/`.
Outputs go to `reports/figures/` and `reports/week2_cv_log.csv`. Headless run:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Team22_Week2_FeatureEngineering.ipynb
```
All randomness uses `random_state=42`; `X_test` is used only in the final cell.

Export the PDF with the browser-based route so the styled ablation tables render (needs `pip install "nbconvert[webpdf]"` once):
```bash
jupyter nbconvert --to webpdf notebooks/Team22_Week2_FeatureEngineering.ipynb
```

## Run the Week 3 notebook
```bash
jupyter notebook notebooks/Team22_Week3_Modelling.ipynb
```
Then **Kernel → Restart & Run All** (≈ 21 min measured for the full run, 21.1 min on 2026-11-30; the Random Forest search alone takes ≈ 13 min at `n_jobs=4`). Every model is the Week 2 pipeline with only the `model` step swapped; the helpers live in `src/airline_fe/modelling.py`.
- The fitted `preprocess` + `select` steps are cached on disk (default: `<system temp>/airline_fe_cache`, override with the `AIRLINE_FE_CACHE` environment variable), so `CappedRFECV` runs once per fold instead of once per search candidate. Deleting the cache only costs runtime.
- Outputs: `reports/week3_tuning_report.csv`, `reports/week3_model_comparison.csv`, `reports/figures/week3_*.png`, and the best pipeline in `models/week3_best_pipeline.joblib` (for the Week 4 app).
- `X_test` is used only from §9 on, after every model is fixed.

Tests (run from the repo root):
```bash
PYTHONPATH=src pytest
```
In PowerShell: `$env:PYTHONPATH = "src"; pytest`.

## Deploy the Week 4 app (Docker, own domain)

What runs: two containers. `app` is the Streamlit app (`app/streamlit_app.py`, model `models/week3_best_pipeline.joblib`); it is not reachable from outside. `caddy` listens on ports 80/443, gets and renews the HTTPS certificate (Let's Encrypt) and forwards traffic, including Streamlit's WebSocket, to `app`.

```text
browser ──https──> caddy :443 ──> app :8501 (internal network only)
```

### What you need
- A Linux server (Ubuntu 22.04/24.04), at least 1 vCPU and 2 GB RAM, with a public IP and SSH access.
- A domain or subdomain you control, e.g. `satisfaction.example.com`.
- Read access to this GitHub repository from the server (if the repo is private: `gh auth login` or an SSH deploy key).

### 1. DNS (do this first, it can take a few minutes to propagate)
At your domain registrar, create an **A record**: `satisfaction.example.com` → `<server IP>`. Check from your laptop:
```bash
nslookup satisfaction.example.com     # must print the server IP
```

### 2. Prepare the server (once)
```bash
ssh <user>@<server IP>

# Docker Engine + compose plugin (official script)
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER && newgrp docker
docker --version && docker compose version

# Firewall: only SSH and web
sudo ufw allow OpenSSH && sudo ufw allow 80/tcp && sudo ufw allow 443/tcp && sudo ufw allow 443/udp
sudo ufw --force enable
```
Ports 80 and 443 must be free (stop any nginx/apache already on the server: `sudo systemctl disable --now nginx apache2`).

### 3. Get the code and set the domain
```bash
git clone https://github.com/Arsen-kbtu/ML-project.git
cd ML-project
cp .env.domain .env
nano .env            # set DOMAIN=satisfaction.example.com (no https://, no trailing slash)
```

### 4. Build and start
```bash
docker compose up -d --build
```
The first build takes a few minutes. It fails on purpose if the model file is not the expected one (SHA-256 `8207f34a`) or does not load with the pinned library versions; in that case nothing is deployed.

### 5. Check it works
```bash
docker compose ps                    # app: "healthy", caddy: "running"
docker compose logs caddy | grep -i "certificate obtained"
curl -I https://satisfaction.example.com     # HTTP/2 200
```
Then open `https://satisfaction.example.com` in a browser: click each preset, confirm the waterfall image shows (Preset 2 must show `48.9%`), and download the HTML report. Finally repeat the phone check from `app/README.md` (mobile data, private window).

### Everyday commands (run in `ML-project/` on the server)
| Task | Command |
|---|---|
| Deploy a new version from `main` | `git pull && docker compose up -d --build` |
| Live logs | `docker compose logs -f app` (or `caddy`) |
| Restart | `docker compose restart app` |
| Stop everything | `docker compose down` |
| Remove old images | `docker image prune -f` |

Both containers restart automatically after a crash or a server reboot (`restart: unless-stopped`). Do not run `docker compose down -v`: the `-v` deletes Caddy's certificate volume and forces a new certificate request.

### Try it on your laptop first (optional)
Needs Docker Desktop (`brew install --cask docker` on macOS) and no domain:
```bash
docker build -t team22-airline-satisfaction .
docker run --rm -p 8501:8501 team22-airline-satisfaction
# open http://localhost:8501
```
To test the full app + Caddy stack locally, put `DOMAIN=localhost` in `.env` and run `docker compose up --build`; open `https://localhost` and accept the browser warning (Caddy uses a self-signed certificate for `localhost`).

### Troubleshooting
| Symptom | Cause and fix |
|---|---|
| `set DOMAIN in .env` when starting | `.env` is missing or has no `DOMAIN`: repeat step 3 |
| Caddy log shows ACME / challenge errors, no certificate | DNS does not point at this server yet, or ports 80/443 are closed: re-check steps 1–2, then `docker compose restart caddy` |
| `address already in use` on 80 or 443 | Another web server is running: stop it (step 2) |
| `app` stays `unhealthy`, `caddy` never starts | `docker compose logs app`. Usually not enough RAM: raise `mem_limit` in `docker-compose.yml` or use a bigger server |
| Build stops at `model OK` check with `InconsistentVersionWarning` or a fingerprint mismatch | The model and the pins in `app/requirements.txt` do not match: do not edit the pins; re-export the model as described in `app/README.md` |
| `RuntimeError: Expected ASGI message 'http.response.start'` in the app log | A newer Starlette got installed. Starlette ≥ 1.8.0 breaks Streamlit 1.58's gzip middleware, so `app/requirements.txt` pins `starlette==1.7.0` and `uvicorn==0.56.0`: keep those pins and rebuild with `docker compose build --no-cache app` |
