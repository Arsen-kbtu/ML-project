"""Unit tests for the Week 4 Streamlit app logic (docs/spec-week4.md §9). No Streamlit import."""

import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import core  # noqa: E402
import make_backup  # noqa: E402
from airline_fe import modelling  # noqa: E402

EXPECTED = {
    1: {"verdict": "Satisfied", "score_text": "99.8%", "band": "High confidence", "rule": "R1"},
    2: {"verdict": "Neutral or Dissatisfied", "score_text": "48.9%", "band": "Borderline",
        "rule": "R2"},
    3: {"verdict": "Neutral or Dissatisfied", "score_text": "< 0.1%", "band": "High confidence",
        "rule": "R5"},
}
NARRATIVES = {
    1: ("The model associates travelling on business with Satisfied (+1.54 log-odds), Online "
        "Boarding rated 4 with Satisfied (+0.97 log-odds) and In-flight Wifi Service rated 4 with "
        "Satisfied (+0.82 log-odds). No factor pushes noticeably the other way (every opposing "
        "contribution is below 0.10 log-odds). Overall, the 20 model features move the score from "
        "the baseline of -0.60 to +6.41 log-odds (P(Satisfied) = 99.8%)."),
    2: ("The model associates being a first-time customer with Neutral or Dissatisfied (-1.75 "
        "log-odds), In-flight Wifi Service rated 4 with Satisfied (+1.41 log-odds) and In-flight "
        "Service rated 5 with Satisfied (+1.25 log-odds). Overall, the 20 model features move the "
        "score from the baseline of -0.60 to -0.04 log-odds (P(Satisfied) = 48.9%)."),
    3: ("The model associates travelling for personal reasons with Neutral or Dissatisfied (-4.82 "
        "log-odds), In-flight Wifi Service rated 2 with Neutral or Dissatisfied (-1.74 log-odds) "
        "and Online Boarding rated 2 with Neutral or Dissatisfied (-1.36 log-odds). The strongest "
        "factor pointing the other way is Check-in Service rated 5 (+1.10 log-odds). Overall, the "
        "20 model features move the score from the baseline of -0.60 to -8.05 log-odds "
        "(P(Satisfied) < 0.1%)."),
}
INT_BOUNDS = {"Age": (7, 85), "Flight Distance": (31, 4983), "Departure Delay": (0, 1600),
              "Arrival Delay": (0, 1600)}
OPTIONS = {"Gender": ["Female", "Male"], "Customer Type": ["Returning", "First-time"],
           "Type of Travel": ["Business", "Personal"],
           "Class": ["Economy", "Economy Plus", "Business"]}


def inputs_of(i, **changes):
    d = dict(core.PRESETS[i]["inputs"])
    d.update(changes)
    return d


def logit(p):
    return math.log(p / (1 - p))


def test_model_loads():  # T1
    pipe = core.load_pipeline()
    assert [name for name, _ in pipe.steps] == ["preprocess", "select", "model"]
    assert isinstance(pipe.named_steps["model"], HistGradientBoostingClassifier)
    assert list(pipe[:-1].get_feature_names_out()) == core.MODEL_FEATURES


def test_model_fingerprint():  # T2
    assert core.model_fingerprint() == "8207f34a"


def test_preset_schema():  # T3
    for preset in core.PRESETS.values():
        inputs = preset["inputs"]
        assert list(inputs) == core.RAW_COLUMNS
        for c, (lo, hi) in INT_BOUNDS.items():
            assert lo <= inputs[c] <= hi, c
        for c in core.LIKERT_USED + ["Seat Comfort", "Food and Drink"]:
            assert inputs[c] in {0, 1, 2, 3, 4, 5}, c
        for c, options in OPTIONS.items():
            assert inputs[c] in options, c


@pytest.mark.parametrize("i", [1, 2, 3])
def test_preset_predictions(i):  # T4
    inputs = core.PRESETS[i]["inputs"]
    pred = core.predict(inputs)
    exp = EXPECTED[i]
    assert pred.verdict == exp["verdict"]
    assert pred.score_text == exp["score_text"]
    assert pred.band == exp["band"]
    assert core.recommend(pred, inputs)[0] == exp["rule"]
    assert abs(pred.p - core.PRESETS[i]["expected_p"]) < 1e-6
    assert {1: pred.p > 0.95, 2: 0.40 <= pred.p <= 0.60, 3: pred.p < 0.05}[i]


@pytest.mark.parametrize("i", [1, 2, 3])
def test_shap_additivity(i):  # T5
    inputs = core.PRESETS[i]["inputs"]
    expl = core.explain(inputs)
    p = core.predict(inputs).p
    assert abs(float(expl.base_values) + float(np.sum(expl.values)) - logit(p)) < 1e-4


def test_shap_base_value():  # T6
    assert abs(float(core.explain(core.PRESETS[1]["inputs"]).base_values) - (-0.6026)) < 1e-3


def test_explain_matches_modelling():  # T7
    for i in (1, 2, 3):
        inputs = core.PRESETS[i]["inputs"]
        ref = modelling.shap_explanation(core.load_pipeline(), core.build_frame(inputs))[0].values
        assert np.allclose(core.explain(inputs).values, ref, rtol=0, atol=1e-9)


def test_display_names():  # T8
    labels = (["Returning customer (1 = yes)", "Personal trip (1 = yes)",
               "Class (0 Eco · 1 Eco+ · 2 Bus)", "Departure Delay (min)"]
              + [f"{c} (0–5)" for c in core.LIKERT_USED]
              + [f"{c} N/A (1 = yes)" for c in ["Departure and Arrival Time Convenience",
                                                 "Ease of Online Booking", "Online Boarding",
                                                 "In-flight Wifi Service"]])
    assert list(core.explain(core.PRESETS[1]["inputs"]).feature_names) == labels


def test_unused_features_no_effect():  # T9
    base = core.predict(core.PRESETS[2]["inputs"]).p
    changed = inputs_of(2, **{"Gender": "Female", "Age": 70, "Flight Distance": 3000,
                              "Arrival Delay": 300.0, "Seat Comfort": 5, "Food and Drink": 5})
    assert abs(core.predict(changed).p - base) < 1e-12


def test_arrival_delay_nan():  # T10
    pred = core.predict(inputs_of(2, **{"Arrival Delay": float("nan")}))
    assert math.isfinite(pred.p)


@pytest.mark.parametrize("i", [1, 2, 3])
def test_narrative_presets(i):  # T11
    inputs = core.PRESETS[i]["inputs"]
    text = core.narrative(core.explain(inputs), core.predict(inputs))
    assert text == NARRATIVES[i]
    assert "cause" not in text.lower()


def test_recommendation_rules():  # T12
    rules = {i: core.recommend(core.predict(p["inputs"]), p["inputs"])
             for i, p in core.PRESETS.items()}
    assert [rules[i][0] for i in (1, 2, 3)] == ["R1", "R2", "R5"]
    assert "On-board Service (rated 1)" in rules[3][1]

    def synthetic(p):
        return core.Prediction(p, int(p >= 0.5), "", core.confidence_band(p), core.format_score(p))

    assert core.recommend(synthetic(0.50), inputs_of(2, **{"Type of Travel": "Personal"}))[0] == "R3"
    assert core.recommend(synthetic(0.10), inputs_of(2))[0] == "R4"
    no_ratings = inputs_of(3, **{c: 0 for c in core.LIKERT_USED})
    assert "the overall journey" in core.recommend(synthetic(0.10), no_ratings)[1]


def test_format_score():  # T13
    cases = {0.9995: "> 99.9%", 0.999: "99.9%", 0.489238: "48.9%", 0.001: "0.1%",
             0.0003: "< 0.1%"}
    for p, text in cases.items():
        assert core.format_score(p) == text


def test_confidence_band():  # T14
    cases = {0.3499: "High confidence", 0.35: "Borderline", 0.65: "Borderline",
             0.6501: "High confidence"}
    for p, band in cases.items():
        assert core.confidence_band(p) == band


def test_live_flip():  # T15
    pred = core.predict(inputs_of(2, **{"In-flight Wifi Service": 5}))
    assert pred.label == 1
    assert pred.score_text == "99.5%"


def test_waterfall_png():  # T16
    plt.close("all")
    png = core.waterfall_png(core.explain(core.PRESETS[1]["inputs"]))
    assert png.startswith(b"\x89PNG")
    assert plt.get_fignums() == []


def test_html_report():  # T17
    inputs = inputs_of(2, **{"Arrival Delay": float("nan"), "Gate Location": 0})
    result = core.analyse(inputs)
    html = core.html_report(result, datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc))
    for needle in ["data:image/png;base64,", "8207f34a", "uncalibrated",
                   result.prediction.verdict, "N/A (0)", "unknown", *core.RAW_COLUMNS]:
        assert needle in html, needle
    for forbidden in ["<script", "<link", "http://", "https://"]:
        assert forbidden not in html, forbidden


def test_match_preset():  # T18
    for i in (1, 2, 3):
        assert core.match_preset(dict(core.PRESETS[i]["inputs"])) == i
    assert core.match_preset(inputs_of(1, Age=57)) is None


def test_make_backup(tmp_path):  # T19
    paths = make_backup.main(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["preset_1.html", "preset_2.html",
                                                         "preset_3.html"]
    assert [p.name for p in paths] == ["preset_1.html", "preset_2.html", "preset_3.html"]
    for i in (1, 2, 3):
        assert core.PRESETS[i]["label"] in (tmp_path / f"preset_{i}.html").read_text("utf-8")


def test_requirements():  # T20
    text = (ROOT / "app" / "requirements.txt").read_text("utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    assert all("==" in line for line in lines)
    for pkg in ("jinja2", "streamlit", "shap"):
        assert any(line.startswith(pkg + "==") for line in lines), pkg
    assert "xgboost" not in text and "seaborn" not in text
