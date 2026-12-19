import numpy as np
import requests
import streamlit as st

API_URL = "https://f1-telemetry-anomaly-detector.onrender.com/score"

st.set_page_config(
    page_title="F1 Telemetry Anomaly Detector",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("F1 Telemetry Anomaly Detector")
st.caption("Multivariate Fault Detection via Continuous PCA (SPE & Hotelling’s T²)")

with st.expander("Why this exists & model benchmarks", expanded=False):
    st.markdown(
        """
        Simple threshold alerts miss correlated mechanical faults—such as early brake fade,
        where peak speed barely shifts yet the coupling between **Speed**, **Throttle**, **RPM**,
        and **longitudinal deceleration** drifts out of sync.

        * **Explained Variance:** 87.0% (`k=3` continuous components)
        * **Healthy False-Alarm Rate:** 1.1–1.3% (held-out 2025 Las Vegas GP laps)
        * **Inference Latency:** 0.765 ms/lap
        * **Real DNF Validation:** 15–59% alarm rate on Max Verstappen’s 2024 Australian GP brake failure
        """
    )

# Sidebar controls
st.sidebar.header("Telemetry Scenario")
scenario = st.sidebar.selectbox(
    "Lap Profile",
    [
        "Healthy Lap (Baseline)",
        "Fault: Corner Brake Fade",
        "Fault: Straight-Line Power Clipping",
        "Fault: RPM Sensor Drift",
    ],
)
compound = st.sidebar.selectbox("Tire Compound", ["HARD", "MEDIUM"])
severity = st.sidebar.slider("Fault Severity", min_value=0.5, max_value=2.0, value=1.0, step=0.1)


def generate_lap(mode: str, sev: float):
    n = 500
    s = np.linspace(0, 1, n, endpoint=False)
    corner = (
        np.exp(-((s - 0.22) / 0.04) ** 2)
        + np.exp(-((s - 0.55) / 0.045) ** 2)
        + np.exp(-((s - 0.82) / 0.04) ** 2)
    )
    speed = 310 - 155 * corner
    throttle = np.clip(100 - 95 * corner, 0, 100)
    rpm = 11800 - 2600 * corner
    long_accel = np.where(corner > 0.35, -18 * corner, -18 * -0.18)

    if "Brake Fade" in mode:
        mask = (s > 0.18) & (s < 0.32)
        speed[mask] += 38 * sev
        long_accel[mask] += 12 * sev
        throttle[mask] = np.clip(throttle[mask] + 22 * sev, 0, 100)
    elif "Power Clipping" in mode:
        mask = (s > 0.36) & (s < 0.50)
        speed[mask] -= 32 * sev
        rpm[mask] -= 1400 * sev
    elif "Sensor Drift" in mode:
        rpm += 1100 * s * sev

    return {
        "compound": compound,
        "speed": np.round(speed, 2).tolist(),
        "throttle": np.round(throttle, 2).tolist(),
        "rpm": np.round(rpm, 1).tolist(),
        "long_accel": np.round(long_accel, 3).tolist(),
    }


payload = generate_lap(scenario, severity)

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("500-Point Distance-Aligned Telemetry")
    st.line_chart(
        {
            "Speed (km/h)": payload["speed"],
            "Throttle (%)": payload["throttle"],
        }
    )
    st.caption(f"Live API endpoint: `{API_URL}` · [OpenAPI Docs](https://f1-telemetry-anomaly-detector.onrender.com/docs)")

with col2:
    st.subheader("Live Inference")
    if st.button("Run Anomaly Check", type="primary", use_container_width=True):
        with st.spinner("Calling Render API (first call after idle may take ~45s)..."):
            try:
                r = requests.post(API_URL, json=payload, timeout=90)
                r.raise_for_status()
                data = r.json()

                is_anom = data.get("is_anomalous_lap", False)
                st.metric("Lap Status", "Anomalous" if is_anom else "Nominal")
                st.metric("Alarm Rate", f"{data.get('alarm_rate', 0) * 100:.1f}%")
                st.metric("Peak Combined Score", f"{data.get('peak_combined_score', 0):.2f}x")
            except Exception as exc:
                st.error(f"Request failed: {exc}")
    else:
        st.info("Click **Run Anomaly Check** to score the current 500-point lap against your live FastAPI model.")