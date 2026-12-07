import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib
matplotlib.use("Agg")

# Business logic of the Streamlit app (docs/spec-week4.md §3.1). No Streamlit import:
# the UI layer (streamlit_app.py), the offline backup (make_backup.py) and the tests
# all call the functions below.

import base64
import hashlib
import io
import math
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

import jinja2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from airline_fe import modelling
from airline_fe.config import LIKERT

MODEL_PATH = ROOT / "models" / "week3_best_pipeline.joblib"
MODEL_FILE = MODEL_PATH.name

# ---------------------------------------------------------------------------
# Columns and features
# ---------------------------------------------------------------------------
CATEGORICAL = ["Gender", "Customer Type", "Type of Travel", "Class"]
RAW_COLUMNS = ["Gender", "Age", "Customer Type", "Type of Travel", "Class",
               "Flight Distance", "Departure Delay", "Arrival Delay", *LIKERT]

MODEL_FEATURES = [
    "Customer Type_Returning", "Type of Travel_Personal", "Class", "log1p_Departure Delay",
    "Departure and Arrival Time Convenience", "Ease of Online Booking", "Check-in Service",
    "Online Boarding", "Gate Location", "On-board Service", "Leg Room Service", "Cleanliness",
    "In-flight Service", "In-flight Wifi Service", "In-flight Entertainment", "Baggage Handling",
    "Departure and Arrival Time Convenience_is_na", "Ease of Online Booking_is_na",
    "Online Boarding_is_na", "In-flight Wifi Service_is_na",
]
UNUSED_FEATURES = ["Gender", "Age", "Flight Distance", "Arrival Delay", "Seat Comfort",
                   "Food and Drink"]
LIKERT_USED = [c for c in LIKERT if c not in ("Seat Comfort", "Food and Drink")]

CLASS_NAMES = {0: "Economy", 1: "Economy Plus", 2: "Business"}

DISPLAY_NAMES = {
    "Customer Type_Returning": "Returning customer (1 = yes)",
    "Type of Travel_Personal": "Personal trip (1 = yes)",
    "Class": "Class (0 Eco · 1 Eco+ · 2 Bus)",
    "log1p_Departure Delay": "Departure Delay (min)",
    **{c: f"{c} (0–5)" for c in LIKERT_USED},
    **{f"{c}_is_na": f"{c} N/A (1 = yes)" for c in LIKERT_USED},
}

# ---------------------------------------------------------------------------
# Fixed texts
# ---------------------------------------------------------------------------
DISCLAIMER = ("This is the model's output, not a calibrated probability: it ranks passengers "
              "reliably but is not an exact chance of satisfaction.")
BAND_TEXT = {
    "High confidence": ("Confidence: High (score outside 0.35–0.65; 2.6% of test passengers in "
                        "this zone are misclassified)."),
    "Borderline": ("Confidence: Borderline (score within 0.35–0.65; 42.6% of test passengers in "
                   "this zone are misclassified)."),
}
ASYMMETRY_NOTE = ("Borderline cases are treated as at-risk because missing an unhappy passenger "
                  "(predicting Satisfied for a dissatisfied one) is the costlier error.")


def shap_caption(base: float) -> str:
    """The §6.2 caption under the waterfall; ``base`` is E[f(x)] in log-odds."""
    return (f"Bars show each feature's push on the log-odds of Satisfied. E[f(x)] = {base:+.2f} "
            "is the model's average output (the baseline passenger); f(x) is this passenger's "
            "log-odds, and f(x) > 0 means a score above 50%. Feature values are shown in the "
            "passenger's own units. The smallest contributions are combined in the bottom bar.")


# ---------------------------------------------------------------------------
# Presets: real, correctly classified X_test rows (spec §5)
# ---------------------------------------------------------------------------
PRESET_1 = {  # Business Class (Satisfied)
    "Gender": "Male", "Age": 56, "Customer Type": "Returning", "Type of Travel": "Business",
    "Class": "Business", "Flight Distance": 1727, "Departure Delay": 10, "Arrival Delay": 0.0,
    "Departure and Arrival Time Convenience": 1, "Ease of Online Booking": 4, "Check-in Service": 3,
    "Online Boarding": 4, "Gate Location": 4, "On-board Service": 5, "Seat Comfort": 5,
    "Leg Room Service": 5, "Cleanliness": 3, "Food and Drink": 3, "In-flight Service": 5,
    "In-flight Wifi Service": 4, "In-flight Entertainment": 5, "Baggage Handling": 5,
}
PRESET_2 = {  # Economy, Business Trip (Borderline / At-Risk)
    "Gender": "Male", "Age": 24, "Customer Type": "First-time", "Type of Travel": "Business",
    "Class": "Economy", "Flight Distance": 430, "Departure Delay": 0, "Arrival Delay": 0.0,
    "Departure and Arrival Time Convenience": 5, "Ease of Online Booking": 4, "Check-in Service": 3,
    "Online Boarding": 4, "Gate Location": 3, "On-board Service": 1, "Seat Comfort": 1,
    "Leg Room Service": 3, "Cleanliness": 1, "Food and Drink": 1, "In-flight Service": 5,
    "In-flight Wifi Service": 4, "In-flight Entertainment": 1, "Baggage Handling": 4,
}
PRESET_3 = {  # Economy, Personal Trip (Dissatisfied)
    "Gender": "Male", "Age": 40, "Customer Type": "Returning", "Type of Travel": "Personal",
    "Class": "Economy", "Flight Distance": 209, "Departure Delay": 0, "Arrival Delay": 0.0,
    "Departure and Arrival Time Convenience": 5, "Ease of Online Booking": 2, "Check-in Service": 5,
    "Online Boarding": 2, "Gate Location": 4, "On-board Service": 1, "Seat Comfort": 3,
    "Leg Room Service": 5, "Cleanliness": 3, "Food and Drink": 3, "In-flight Service": 4,
    "In-flight Wifi Service": 2, "In-flight Entertainment": 3, "Baggage Handling": 3,
}
PRESETS = {
    1: {"label": "Preset 1: Business Class (Satisfied)", "test_position": 23934,
        "test_index": 76920, "id": 76921, "expected_p": 0.998364, "inputs": PRESET_1},
    2: {"label": "Preset 2: Economy, Business Trip (Borderline / At-Risk)", "test_position": 18149,
        "test_index": 15169, "id": 15170, "expected_p": 0.489238, "inputs": PRESET_2},
    3: {"label": "Preset 3: Economy, Personal Trip (Dissatisfied)", "test_position": 25928,
        "test_index": 50538, "id": 50539, "expected_p": 0.000319, "inputs": PRESET_3},
}


# ---------------------------------------------------------------------------
# Model and explainer (loaded once per process)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_pipeline():
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_explainer():
    return shap.TreeExplainer(load_pipeline().named_steps["model"])


@lru_cache(maxsize=1)
def model_fingerprint() -> str:
    return hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Input frame and prediction
# ---------------------------------------------------------------------------
def _is_nan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def build_frame(inputs: dict) -> pd.DataFrame:
    """One row, the 22 raw columns in CSV order, with the dtypes the pipeline was fitted on."""
    row = {}
    for c in RAW_COLUMNS:
        v = inputs[c]
        if c in CATEGORICAL:
            row[c] = str(v)
        elif c == "Arrival Delay":
            row[c] = float("nan") if _is_nan(v) else float(v)
        else:
            row[c] = int(v)
    return pd.DataFrame([row], columns=RAW_COLUMNS)


def format_score(p: float) -> str:
    if p > 0.999:
        return "> 99.9%"
    if p < 0.001:
        return "< 0.1%"
    return f"{100 * p:.1f}%"


def confidence_band(p: float) -> str:
    return "Borderline" if 0.35 <= p <= 0.65 else "High confidence"


@dataclass(frozen=True)
class Prediction:
    p: float
    label: int
    verdict: str
    band: str
    score_text: str


def predict(inputs: dict) -> Prediction:
    X = build_frame(inputs)
    pipe = load_pipeline()
    p = float(pipe.predict_proba(X)[0, 1])
    label = int(pipe.predict(X)[0])
    verdict = "Satisfied" if label == 1 else "Neutral or Dissatisfied"
    return Prediction(p, label, verdict, confidence_band(p), format_score(p))


# ---------------------------------------------------------------------------
# SHAP (log-odds only)
# ---------------------------------------------------------------------------
def explain(inputs: dict) -> shap.Explanation:
    """Single-row SHAP explanation in log-odds, values shown in the passenger's own units."""
    X = build_frame(inputs)
    Xt = load_pipeline()[:-1].transform(X)
    e = load_explainer()(Xt)
    if e.values.ndim == 3:
        e = e[:, :, 1]
    r = modelling.to_raw_units(e, X)
    r.feature_names = [DISPLAY_NAMES[f] for f in MODEL_FEATURES]
    return r[0]


def waterfall_png(expl: shap.Explanation) -> bytes:
    shap.plots.waterfall(expl, max_display=12, show=False)
    fig = plt.gcf()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Narrative (spec §6.3)
# ---------------------------------------------------------------------------
def _direction(v: float) -> str:
    return "Satisfied" if v > 0 else "Neutral or Dissatisfied"


def _phrase(feature: str, value: float) -> str:
    """Plain-language phrase for one model feature; ``value`` is in the passenger's units."""
    if feature in LIKERT_USED:
        k = int(round(value))
        return f"{feature} rated N/A (0)" if k == 0 else f"{feature} rated {k}"
    if feature == "Customer Type_Returning":
        return "being a returning customer" if value == 1 else "being a first-time customer"
    if feature == "Type of Travel_Personal":
        return "travelling for personal reasons" if value == 1 else "travelling on business"
    if feature == "Class":
        return f"flying {CLASS_NAMES[int(round(value))]}"
    if feature == "log1p_Departure Delay":
        return f"a departure delay of {int(round(value))} min"
    if feature.endswith("_is_na"):
        c = feature.removesuffix("_is_na")
        return f"{c} marked N/A" if value == 1 else f"{c} being rated (not N/A)"
    raise KeyError(feature)


def narrative(expl: shap.Explanation, pred: Prediction) -> str:
    v = np.asarray(expl.values, dtype=float)
    data = np.asarray(expl.data, dtype=float)
    base = float(expl.base_values)
    order = sorted(range(len(MODEL_FEATURES)), key=lambda j: -abs(v[j]))   # stable: ties keep order
    top = order[:3]
    parts = [f"{_phrase(MODEL_FEATURES[j], data[j])} with {_direction(v[j])} ({v[j]:+.2f} log-odds)"
             for j in top]
    sentences = [f"The model associates {parts[0]}, {parts[1]} and {parts[2]}."]

    def opposes(x: float) -> bool:
        return (pred.label == 1 and x < 0) or (pred.label == 0 and x > 0)

    if not any(opposes(v[j]) for j in top):
        others = [j for j in order[3:] if opposes(v[j])]
        if others and abs(v[others[0]]) >= 0.10:
            j = others[0]
            sentences.append(f"The strongest factor pointing the other way is "
                             f"{_phrase(MODEL_FEATURES[j], data[j])} ({v[j]:+.2f} log-odds).")
        else:
            sentences.append("No factor pushes noticeably the other way (every opposing "
                             "contribution is below 0.10 log-odds).")

    fx = base + v.sum()
    s = "= " + pred.score_text if pred.score_text[0].isdigit() else pred.score_text
    sentences.append(f"Overall, the 20 model features move the score from the baseline of "
                     f"{base:+.2f} to {fx:+.2f} log-odds (P(Satisfied) {s}).")
    return " ".join(sentences)


# ---------------------------------------------------------------------------
# Recommendation (spec §6.4)
# ---------------------------------------------------------------------------
def _weakest(inputs: dict) -> str:
    rated = [(int(inputs[c]), c) for c in LIKERT_USED if 1 <= int(inputs[c]) <= 5]
    if not rated:
        return "the overall journey"
    k = min(r for r, _ in rated)
    c = next(c for r, c in rated if r == k)            # ties: first in config.LIKERT order
    return f"{c} (rated {k})"


def recommend(pred: Prediction, inputs: dict) -> tuple[str, str]:
    p = pred.p
    business = inputs["Type of Travel"] == "Business"
    if p > 0.65:
        return "R1", ("Low risk. No service-recovery action needed: send the standard loyalty "
                      "thank-you message.")
    if 0.35 <= p <= 0.65 and business and inputs["Class"] == "Economy":
        return "R2", ("Borderline case in the riskiest segment (business trip in Economy, Week 3 "
                      "error analysis). Treat as at-risk: offer a priority-boarding voucher for the "
                      "next trip and send a follow-up survey within 48 h.")
    if 0.35 <= p <= 0.65:
        return "R3", ("Borderline case: the score is unreliable here (42.6% of test passengers in "
                      "this band are misclassified). Treat as at-risk: send a follow-up survey "
                      "within 48 h.")
    if business:
        return "R4", ("High risk of dissatisfaction on a business trip. Trigger service recovery "
                      "within 24 h through the corporate-accounts team, starting with "
                      f"{_weakest(inputs)}.")
    return "R5", ("High risk of dissatisfaction. Trigger service recovery within 24 h (apology "
                  f"plus travel voucher), starting with {_weakest(inputs)}.")


# ---------------------------------------------------------------------------
# Presets matching and the full analysis
# ---------------------------------------------------------------------------
def _same(a, b) -> bool:
    if _is_nan(a) or _is_nan(b):
        return _is_nan(a) and _is_nan(b)
    return a == b


def match_preset(inputs: dict) -> int | None:
    for i, preset in PRESETS.items():
        if all(_same(inputs.get(c), preset["inputs"][c]) for c in RAW_COLUMNS):
            return i
    return None


@dataclass(frozen=True)
class AppResult:
    inputs: dict
    prediction: Prediction
    expl: shap.Explanation
    narrative: str
    rule_id: str
    recommendation: str
    png: bytes
    preset_id: int | None


def analyse(inputs: dict) -> AppResult:
    pred = predict(inputs)
    expl = explain(inputs)
    rule_id, text = recommend(pred, inputs)
    return AppResult(inputs=dict(inputs), prediction=pred, expl=expl,
                     narrative=narrative(expl, pred), rule_id=rule_id, recommendation=text,
                     png=waterfall_png(expl), preset_id=match_preset(inputs))


# ---------------------------------------------------------------------------
# Self-contained HTML report (spec §6.5)
# ---------------------------------------------------------------------------
_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Airline Passenger Satisfaction: Prediction Report</title>
<style>
body { font-family: Arial, Helvetica, sans-serif; max-width: 960px; margin: 24px auto; padding: 0 16px; color: #1a1a1a; line-height: 1.45; }
h1 { font-size: 24px; margin-bottom: 4px; }
h2 { font-size: 18px; margin-top: 28px; border-bottom: 1px solid #ccc; padding-bottom: 4px; }
.meta { color: #555; font-size: 13px; }
.verdict { font-size: 20px; font-weight: bold; padding: 10px 14px; border-radius: 6px; }
.satisfied { background: #e3f4e6; color: #1d6b2c; }
.dissatisfied { background: #fbe6e6; color: #9b1c1c; }
.note { color: #555; font-size: 13px; }
img { max-width: 100%; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { border: 1px solid #ccc; padding: 5px 8px; text-align: left; }
th { background: #f2f2f2; }
footer { margin-top: 28px; color: #555; font-size: 13px; }
</style>
</head>
<body>
<h1>Airline Passenger Satisfaction: Prediction Report</h1>
<p class="meta">{{ meta }}</p>
<p><strong>{{ case }}</strong></p>

<h2>Prediction</h2>
<p class="verdict {{ verdict_class }}">Verdict: {{ verdict }}</p>
<p>Model score P(Satisfied) (uncalibrated): <strong>{{ score_text }}</strong></p>
<p>{{ band_text }}</p>
<p><strong>Recommended action ({{ rule_id }}):</strong> {{ recommendation }}</p>
<p class="note">{{ asymmetry_note }}</p>

<h2>Why this prediction? (local SHAP)</h2>
<img alt="SHAP waterfall" src="data:image/png;base64,{{ png_b64 }}">
<p class="note">{{ caption }}</p>
<p>{{ narrative }}</p>

<h2>Passenger inputs</h2>
<table>
<tr><th>Feature</th><th>Value</th><th>Used by model</th></tr>
{% for name, value, used in rows %}<tr><td>{{ name }}</td><td>{{ value }}</td><td>{{ used }}</td></tr>
{% endfor %}</table>

<footer>{{ disclaimer }}</footer>
</body>
</html>
"""
_ENV = jinja2.Environment(autoescape=True)
_TEMPLATE = _ENV.from_string(_REPORT_TEMPLATE)


def _display_value(column: str, value) -> str:
    if column == "Arrival Delay" and _is_nan(value):
        return "unknown"
    if column in LIKERT and int(value) == 0:
        return "N/A (0)"
    if column == "Arrival Delay":
        return str(int(value))
    return str(value)


def html_report(result: AppResult, generated_at: datetime) -> str:
    pred = result.prediction
    case = (f"Case: {PRESETS[result.preset_id]['label']}" if result.preset_id is not None
            else "Case: Custom input")
    rows = [(c, _display_value(c, result.inputs[c]), "No" if c in UNUSED_FEATURES else "Yes")
            for c in RAW_COLUMNS]
    return _TEMPLATE.render(
        meta=(f"Generated {generated_at:%Y-%m-%d %H:%M:%S} UTC · Model {MODEL_FILE} · "
              f"SHA-256 {model_fingerprint()}"),
        case=case,
        verdict=pred.verdict,
        verdict_class="satisfied" if pred.label == 1 else "dissatisfied",
        score_text=pred.score_text,
        band_text=BAND_TEXT[pred.band],
        rule_id=result.rule_id,
        recommendation=result.recommendation,
        asymmetry_note=ASYMMETRY_NOTE,
        png_b64=base64.b64encode(result.png).decode("ascii"),
        caption=shap_caption(float(result.expl.base_values)),
        narrative=result.narrative,
        rows=rows,
        disclaimer=DISCLAIMER,
    )
