"""Streamlit UI for the Week 4 airline-satisfaction app (docs/spec-week4.md §4, §6).

Thin layer only: every computed value comes from core.analyse() and core.html_report().
Run from the repo root: ``streamlit run app/streamlit_app.py``.
"""

import base64
import sys
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

APP_DIR = str(Path(__file__).resolve().parent)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import core  # noqa: E402

st.set_page_config(page_title="Airline Passenger Satisfaction", page_icon="✈️", layout="wide")


@st.cache_resource
def get_pipeline():
    return core.load_pipeline()


@st.cache_resource
def get_explainer():
    return core.load_explainer()


get_pipeline()
get_explainer()

LIKERT_HELP = "0 = not applicable (service not used), not the lowest rating."
UNUSED_CAPTION = ("The pipeline still needs these six inputs, but feature selection (CappedRFECV, "
                  "20 features kept) removed them, so changing them does not change the "
                  "prediction.")


def apply_preset(i: int) -> None:
    for column, value in core.PRESETS[i]["inputs"].items():
        st.session_state[column] = int(value) if column == "Arrival Delay" else value
    st.session_state["arrival_unknown"] = False


def current_inputs() -> dict:
    inputs = {c: st.session_state[c] for c in core.RAW_COLUMNS}
    inputs["Arrival Delay"] = (float("nan") if st.session_state["arrival_unknown"]
                               else float(st.session_state["Arrival Delay"]))
    return inputs


def likert_slider(column: str) -> None:
    st.select_slider(column, options=[0, 1, 2, 3, 4, 5],
                     format_func=lambda v: "N/A (0)" if v == 0 else str(v),
                     help=LIKERT_HELP, key=column)


if "Class" not in st.session_state:
    apply_preset(1)

# ---------------------------------------------------------------------------
# Sidebar (§4.2)
# ---------------------------------------------------------------------------
sb = st.sidebar
sb.header("Passenger input")
for i, preset in core.PRESETS.items():
    sb.button(preset["label"], on_click=apply_preset, args=(i,), key=f"preset_{i}",
              use_container_width=True)

loaded = core.match_preset(current_inputs())
sb.caption(f"Loaded: {core.PRESETS[loaded]['label']}" if loaded is not None else "Custom input")

with sb:
    st.subheader("Trip profile")
    st.radio("Customer Type", ["Returning", "First-time"], horizontal=True, key="Customer Type")
    st.radio("Type of Travel", ["Business", "Personal"], horizontal=True, key="Type of Travel")
    st.selectbox("Class", ["Economy", "Economy Plus", "Business"], key="Class")
    st.number_input("Departure Delay", min_value=0, max_value=1600, step=1, key="Departure Delay")

    st.subheader("Service ratings used by the model")
    for column in core.LIKERT_USED:
        likert_slider(column)

    with st.expander("Not used by the final model (removed by feature selection)", expanded=False):
        st.caption(UNUSED_CAPTION)
        st.radio("Gender", ["Female", "Male"], horizontal=True, key="Gender")
        st.number_input("Age", min_value=7, max_value=85, step=1, key="Age")
        st.number_input("Flight Distance", min_value=31, max_value=4983, step=1,
                        key="Flight Distance")
        st.number_input("Arrival Delay", min_value=0, max_value=1600, step=1,
                        disabled=st.session_state["arrival_unknown"], key="Arrival Delay")
        st.checkbox("Arrival delay unknown (sent as missing; the pipeline imputes the training "
                    "median)", key="arrival_unknown")
        likert_slider("Seat Comfort")
        likert_slider("Food and Drink")

# ---------------------------------------------------------------------------
# Main screen (§6)
# ---------------------------------------------------------------------------
result = core.analyse(current_inputs())
pred = result.prediction

st.title("Airline Passenger Satisfaction Predictor")

st.subheader("Prediction")
if pred.label == 1:
    st.success("Verdict: Satisfied")
else:
    st.error("Verdict: Neutral or Dissatisfied")
st.metric(label="Model score P(Satisfied) (uncalibrated)", value=pred.score_text,
          help=core.DISCLAIMER)
if pred.band == "High confidence":
    st.info(core.BAND_TEXT[pred.band])
else:
    st.warning(core.BAND_TEXT[pred.band])
st.markdown(f"**Recommended action ({result.rule_id}):** {result.recommendation}")
st.caption(core.ASYMMETRY_NOTE)

st.subheader("Why this prediction? (local SHAP)")
st.image(f"data:image/png;base64,{base64.b64encode(result.png).decode('ascii')}")
st.caption(core.shap_caption(float(result.expl.base_values)))
st.markdown(result.narrative)

st.subheader("Backup report")
slug = f"preset_{result.preset_id}" if result.preset_id is not None else "custom"
st.download_button(label="Download HTML Report (Backup)",
                   data=core.html_report(result, datetime.now(timezone.utc)).encode("utf-8"),
                   file_name=f"passenger_report_{slug}.html", mime="text/html",
                   key="download_report")
