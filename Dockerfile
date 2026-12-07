# Week 4 Streamlit app (docs/spec-week4.md) as a container.
# Build from the repo root:  docker build -t team22-airline-satisfaction .
# Run locally:               docker run --rm -p 8501:8501 team22-airline-satisfaction
#
# Python is pinned to 3.14 because the model was pickled with Python 3.14.6 /
# scikit-learn 1.9.0 (spec §2.1); the library pins come from app/requirements.txt.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /srv

# Dependencies first, so code changes do not reinstall them.
COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

# Only what the app needs at runtime: no data/, notebooks/ or tests/ (see .dockerignore).
COPY src/airline_fe/ src/airline_fe/
COPY app/ app/
COPY models/week3_best_pipeline.joblib models/week3_best_pipeline.joblib

RUN useradd --create-home --uid 10001 appuser
USER appuser

# Fail the build, not the live app, if the model is the wrong file or does not unpickle
# with these library versions. Runs as appuser so the matplotlib/numba cache dirs it
# creates in /tmp stay writable at runtime.
RUN python -c "import sys, warnings; \
from sklearn.exceptions import InconsistentVersionWarning; \
warnings.simplefilter('error', InconsistentVersionWarning); \
sys.path.insert(0, 'app'); import core; \
core.load_pipeline(); core.load_explainer(); \
fp = core.model_fingerprint(); assert fp == '8207f34a', fp; print('model OK', fp)"

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "app/streamlit_app.py"]
