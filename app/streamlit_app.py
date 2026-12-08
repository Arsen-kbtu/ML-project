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

# Styling only (colours live in .streamlit/config.toml); a <style>-only st.html takes no space.
st.html("""<style>
[data-testid="stMain"] .block-container { max-width: 1180px; padding-top: 4.5rem; }
[data-testid="stAlertContentSuccess"] p, [data-testid="stAlertContentError"] p {
  font-size: 1.45rem; font-weight: 800; letter-spacing: -0.01em;
}
[data-testid="stMain"] h1 {
  background: linear-gradient(120deg, #0B2545 0%, #134074 55%, #1F6FEB 100%);
  color: #FFFFFF; padding: 1.5rem 1.8rem; border-radius: 18px; letter-spacing: -0.02em;
  box-shadow: 0 10px 28px rgba(11, 37, 69, 0.22);
}
[data-testid="stMain"] h3 {
  border-left: 5px solid #F5A524; padding-left: 0.7rem; margin-top: 1.2rem;
}
[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid #D5DEEA; border-radius: 16px;
  padding: 1rem 1.4rem; box-shadow: 0 2px 10px rgba(15, 30, 51, 0.06);
}
[data-testid="stMain"] [data-testid="stImage"] img {
  background: #FFFFFF; border: 1px solid #D5DEEA; border-radius: 16px; padding: 0.8rem;
  max-width: 860px !important;
}
[data-testid="stDownloadButton"] button {
  background: #1F6FEB; color: #FFFFFF; border: none; font-weight: 700; padding: 0.6rem 1.4rem;
  box-shadow: 0 6px 16px rgba(31, 111, 235, 0.28);
}
[data-testid="stDownloadButton"] button:hover { background: #134074; color: #FFFFFF; }
[data-testid="stSidebar"] h2 { letter-spacing: 0.02em; }
[data-testid="stSidebar"] h3 {
  font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.12em; color: #F5A524;
  border-top: 1px solid #2A4D7A; padding-top: 1rem; margin-top: 0.6rem;
}
[data-testid="stSidebar"] .stButton button { justify-content: flex-start; font-weight: 600; }
</style>""")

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
