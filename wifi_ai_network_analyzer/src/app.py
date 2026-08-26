from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "wifi_condition_model.joblib"

st.set_page_config(
    page_title="Wi-Fi AI Analyzer",
    page_icon="📶",
    layout="centered"
)

st.title("📶 Wi-Fi AI Network Performance Analyzer")
st.write(
    "Enter network-performance metrics to estimate the connection condition "
    "and receive basic troubleshooting guidance."
)

if not MODEL_PATH.exists():
    st.error("Model not found. Run: python src/train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)

signal = st.slider("Signal strength (dBm)", -90, -30, -55)
latency = st.slider("Latency (ms)", 1, 250, 40)
packet_loss = st.slider("Packet loss (%)", 0.0, 20.0, 1.0, 0.1)
throughput = st.slider("Throughput (Mbps)", 1.0, 300.0, 80.0, 1.0)

if st.button("Analyze Network"):
    X = pd.DataFrame([{
        "signal_strength_dbm": signal,
        "latency_ms": latency,
        "packet_loss_percent": packet_loss,
        "throughput_mbps": throughput,
    }])

    prediction = model.predict(X)[0]

    st.subheader(f"Predicted condition: {prediction}")

    tips = []

    if signal < -67:
        tips.append("Signal strength is relatively weak; consider moving closer to the access point.")
    if latency > 100:
        tips.append("Latency is high; investigate congestion, routing, or distance from the access point.")
    if packet_loss > 2:
        tips.append("Packet loss is elevated; check interference, signal quality, or network congestion.")
    if throughput < 25:
        tips.append("Throughput is low; check channel conditions, bandwidth, device capability, and congestion.")

    if tips:
        st.write("### Possible troubleshooting areas")
        for tip in tips:
            st.write(f"- {tip}")
    else:
        st.success("The entered metrics do not show an obvious issue based on these simple rules.")

    st.caption(
        "Prototype note: the model is trained on synthetic data and is intended for demonstration, not production network diagnosis."
    )
