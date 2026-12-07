"""Week 4 ablation study: what each component adds to the final model.

Removes one component at a time from the winning Week 3 pipeline
(FE + CappedRFECV 20 features + tuned HistGradientBoosting) and re-runs the
shared 5-fold ``CV`` on ``X_train`` only. ``X_test`` is never used.

Because every row uses the same ``CV`` object, fold *i* holds the same rows in
every row, so ``delta_roc_auc`` is a paired difference against the full
pipeline and ``paired_delta_std`` is its std across folds (``ddof=1``).
Fold std of each metric uses ``np.std`` (``ddof=0``), as in the Week 2-3 logs.

Run from the repo root:  ``python src/airline_fe/ablation_w4.py``
Writes ``reports/week4_ablation.csv``.
"""

import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_validate, train_test_split

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from airline_fe.config import ID_COL, RANDOM_STATE, TARGET  # noqa: E402
from airline_fe.evaluation import CV, METRICS, SCORING  # noqa: E402
from airline_fe.modelling import make_model_pipeline  # noqa: E402
from airline_fe.pipeline import STEP_KW, build_pipeline  # noqa: E402

DATA_PATH = ROOT / "data" / "raw" / "airline_passenger_satisfaction.csv"
MODEL_PATH = ROOT / "models" / "week3_best_pipeline.joblib"
OUT_PATH = ROOT / "reports" / "week4_ablation.csv"
# Caches the fitted preprocess + select steps (shared by the Full and untuned rows).
CACHE_DIR = Path(tempfile.gettempdir()) / "airline_fe_cache"

FULL = "Full pipeline (FE + CappedRFECV 20 features + tuned HGB)"


def load_train():
    """Load, drop ID, map target, split exactly as in Weeks 2-3; return train only."""
    df = pd.read_csv(DATA_PATH)
    assert df.shape == (129_880, 24), f"unexpected shape {df.shape}"
    X = df.drop(columns=[ID_COL, TARGET])
    y = (df[TARGET] == "Satisfied").astype(int).rename(TARGET)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    assert len(X_train) == 103_904
    return X_train, y_train


def tuned_hgb():
    """Unfitted HGB with the hyperparameters of the saved Week 3 winner."""
    model = joblib.load(MODEL_PATH).named_steps["model"]
    assert isinstance(model, HistGradientBoostingClassifier), type(model)
    return clone(model)


def ablation_pipelines(hgb):
    return {
        FULL: make_model_pipeline(clone(hgb), memory=CACHE_DIR),
        "- Feature selection (all 26 preprocessed features, tuned HGB)":
            build_pipeline(estimator=clone(hgb), **STEP_KW["S4"]),
        "- Missingness flags (S2 preprocessing, 22 features, tuned HGB)":
            build_pipeline(estimator=clone(hgb), **STEP_KW["S2"]),
        "- Feature engineering (S0 raw preprocessing, 22 features, tuned HGB)":
            build_pipeline(estimator=clone(hgb), **STEP_KW["S0"]),
        "- Hyperparameter tuning (default HGB with full FE + CappedRFECV)":
            make_model_pipeline(HistGradientBoostingClassifier(random_state=RANDOM_STATE),
                                memory=CACHE_DIR),
    }


def run(X, y):
    rows, folds = [], {}
    for name, pipe in ablation_pipelines(tuned_hgb()).items():
        t0 = time.perf_counter()
        res = cross_validate(pipe, X, y, cv=CV, scoring=SCORING, n_jobs=-1,
                             return_estimator=True)
        folds[name] = np.asarray(res["test_roc_auc"])
        # Width read from the fold-0 fitted pipeline (no extra fit needed).
        width = res["estimator"][0][:-1].transform(X.iloc[:5]).shape[1]
        row = {"ablation": name, "n_features": width}
        for m in METRICS:
            row[f"{m}_mean"] = float(np.mean(res[f"test_{m}"]))
            row[f"{m}_std"] = float(np.std(res[f"test_{m}"]))
        diff = folds[name] - folds[FULL]
        row["delta_roc_auc"] = float(diff.mean())
        row["paired_delta_std"] = float(diff.std(ddof=1))
        row["cv_time_s"] = time.perf_counter() - t0
        rows.append(row)
        print(f"done: {name}  ({row['cv_time_s']:.0f} s)", flush=True)
    return pd.DataFrame(rows)


def main():
    if hasattr(sys.stdout, "reconfigure"):          # Windows consoles default to cp125x
        sys.stdout.reconfigure(encoding="utf-8")    # and cannot print "±" / "Δ"
    X_train, y_train = load_train()
    table = run(X_train, y_train)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_PATH, index=False, float_format="%.6f")

    show = table.copy()
    for m in METRICS:
        show[m] = [f"{a:.4f} ± {s:.4f}" for a, s in zip(show[f"{m}_mean"], show[f"{m}_std"])]
    show["Δ ROC-AUC vs Full"] = [f"{d:+.5f} ± {s:.5f}" if i else "—" for i, (d, s) in
                                 enumerate(zip(show["delta_roc_auc"], show["paired_delta_std"]))]
    with pd.option_context("display.width", 220, "display.max_colwidth", 80):
        print(show[["ablation", "n_features", *METRICS, "Δ ROC-AUC vs Full"]]
              .to_string(index=False))
    print(f"\nSaved {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
