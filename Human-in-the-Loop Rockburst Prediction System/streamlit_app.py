# streamlit_app.py
import streamlit as st
import requests

FASTAPI_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Rockburst Dashboard", layout="wide")
st.title("⛏️ Rockburst Prediction Dashboard (Human-in-the-loop)")

# --- Prediction Panel ---
st.header("1) Prediction")
with st.form("pred"):
    event_id = st.text_input("Event ID", value="RB_UI_001")
    depth = st.number_input("Depth (m)", value=750.0)
    compressive_strength = st.number_input("Compressive Strength", value=120.5)
    tensile_strength = st.number_input("Tensile Strength", value=10.2)
    tangential_stress = st.number_input("Tangential Stress", value=85.3)
    brittleness_ratio = st.number_input("Brittleness Ratio", value=2.8)
    elastic_strain_energy = st.number_input("Elastic Strain Energy", value=3.1)
    density = st.number_input("Density", value=2.7)
    signal_energy = st.number_input("Signal Energy", value=4500)
    event_duration = st.number_input("Event Duration", value=0.5)
    dominant_frequency = st.number_input("Dominant Frequency", value=120)
    signal_rms = st.number_input("Signal RMS", value=0.8)
    seismic_event_rate = st.number_input("Seismic Event Rate", value=0.0045, format="%.6f")
    peak_ground_acceleration = st.number_input("Peak Ground Acceleration", value=0.75)
    submit_pred = st.form_submit_button("Send to /predict")

if submit_pred:
    payload = {
        "event_id": event_id,
        "depth": depth,
        "compressive_strength": compressive_strength,
        "tensile_strength": tensile_strength,
        "tangential_stress": tangential_stress,
        "brittleness_ratio": brittleness_ratio,
        "elastic_strain_energy": elastic_strain_energy,
        "density": density,
        "signal_energy": signal_energy,
        "event_duration": event_duration,
        "dominant_frequency": dominant_frequency,
        "signal_rms": signal_rms,
        "seismic_event_rate": seismic_event_rate,
        "peak_ground_acceleration": peak_ground_acceleration
    }
    try:
        r = requests.post(FASTAPI_URL + "/predict", json=payload, timeout=20)
        rj = r.json()
        st.success(f"Prediction: {rj.get('prediction')} (Confidence: {rj.get('confidence')}) - ID: {rj.get('prediction_id')}")
        st.session_state['last_prediction_id'] = rj.get('prediction_id')
    except Exception as e:
        st.error(f"Prediction call failed: {e}")

st.markdown('---')

# --- Feedback Panel ---
st.header("2) Feedback (link to last prediction)")
pred_id = st.text_input("Prediction ID (use last prediction or enter manually)", value=st.session_state.get('last_prediction_id', ''))
predicted_class = st.text_input("Predicted Class (from model)", value="")
engineer_class = st.text_input("Engineer Class (your label)", value="")
confidence = st.number_input("Confidence (0-1)", value=0.85)
comments = st.text_area("Comments", value="")

if st.button("Submit Feedback to /feedback"):
    fb_payload = {
        "prediction_id": int(pred_id) if str(pred_id).isdigit() else None,
        "event_id": event_id,
        "predicted_class": predicted_class,
        "engineer_class": engineer_class,
        "confidence": confidence,
        "comments": comments
    }
    try:
        r = requests.post(FASTAPI_URL + "/feedback", json=fb_payload, timeout=10)
        if r.status_code == 200:
            st.success("Feedback saved.")
        else:
            st.error("Feedback failed.")
    except Exception as e:
        st.error(f"Feedback call failed: {e}")

st.markdown('---')

# --- Feedback Log ---
st.header("3) Feedback Log (from backend)")
try:
    feedback_html = requests.get(FASTAPI_URL + "/feedback/list", timeout=10).text
    st.components.v1.html(feedback_html, height=400, scrolling=True)
except Exception as e:
    st.error(f"Could not load feedback log: {e}")
