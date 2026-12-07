# Airline Passenger Satisfaction: Streamlit app (Week 4)

Public URL: https://team22-airline-satisfaction.streamlit.app

The app scores one passenger with the saved Week 3 pipeline (`models/week3_best_pipeline.joblib`, SHA-256 `8207f34a`, HistGradientBoostingClassifier). It shows the verdict, the uncalibrated model score, a confidence band, a recommended action, a local SHAP waterfall in log-odds with a short narrative, and a downloadable HTML report. It does not retrain the model and does not read the raw data.

| File | Role |
|---|---|
| `core.py` | All logic: presets, input frame, prediction, SHAP, narrative, recommendation, waterfall PNG, HTML report |
| `streamlit_app.py` | UI only: sidebar, session state, rendering, download button |
| `make_backup.py` | Writes the three offline demo reports to `reports/demo_backup/` |
| `requirements.txt` | Pinned deployment dependencies (Streamlit Community Cloud reads this file) |

## Local run

Python 3.14, from the repo root, in a clean virtual environment (not Anaconda base):

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -r app/requirements.txt pytest==9.0.3
python -m pytest tests/test_app.py -q
streamlit run app/streamlit_app.py
python app/make_backup.py
```

`make_backup.py` overwrites `reports/demo_backup/preset_{1,2,3}.html`. Commit them again after a run.

## Deployment to Streamlit Community Cloud

1. Sign in to https://share.streamlit.io with a GitHub account that has write access to `Arsen-kbtu/ML-project`.
2. **Create app → Deploy a public app from GitHub**:
   - Repository: `Arsen-kbtu/ML-project`
   - Branch: `main`
   - Main file path: `app/streamlit_app.py`
   - App URL: `team22-airline-satisfaction` (gives https://team22-airline-satisfaction.streamlit.app)
3. **Advanced settings → Python version: 3.14.** If 3.14 is not offered, stop. Re-export the model in an environment that matches an offered Python version, re-run the notebook §12 reload check, update the pins in `requirements.txt` and the fingerprint in `tests/test_app.py`, then deploy.
4. After deploy: **Settings → Sharing → "This app is public and searchable"**.
5. Check the deploy logs: there must be no `InconsistentVersionWarning` and no `ImportError`.

## Access check from another device

On a phone with Wi-Fi off (mobile data only), in a private browser window, signed out of Streamlit and GitHub:

1. Open the URL.
2. Click Preset 2 and confirm the score `48.9%`.
3. Confirm the waterfall image shows.
4. Confirm the report downloads.

Record the date of this check in `docs/demo_script.md`.

## Docker deployment (own domain)

Optional alternative to Streamlit Community Cloud: `Dockerfile` + `docker-compose.yml` (app + Caddy with automatic HTTPS). Step-by-step server setup, commands and troubleshooting are in the root `README.md`, section **Deploy the Week 4 app (Docker, own domain)**.

Note: `requirements.txt` also pins `starlette==1.7.0` and `uvicorn==0.56.0`. Starlette 1.8.0 and later break Streamlit 1.58's gzip middleware (`RuntimeError: Expected ASGI message 'http.response.start'`), on Streamlit Community Cloud as well as in Docker.
