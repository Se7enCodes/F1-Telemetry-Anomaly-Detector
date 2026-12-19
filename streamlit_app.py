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

# Always-visible concise overview so visitors don't have to click to understand the app
st.markdown(
    """
    **What this app does:** Formula 1 cars generate tightly coupled telemetry across every meter of a lap.
    This service models healthy lap physics on a **500-point distance grid** using 4 continuous signals
    (`Speed`, `Throttle`, `RPM`, `Longitudinal Acceleration`) and flags abnormal laps when those signals
    fall out of sync—even if no single number breaks a simple threshold.
    """
)

with st.expander("How the scoring works & model benchmarks", expanded=False):
    st.markdown(
        """
        * **PCA Subspace:** `k = 3` continuous components explaining **87.0%** of healthy telemetry variance (discrete binary Brake/Gear signals were removed to eliminate spatial noise).
        * **SPE (Squared Prediction Error):** Detects *broken relationships* between channels (e.g., high RPM while speed drops).
        * **Hotelling’s T²:** Detects *extreme operating states* along normal patterns.
        * **Control Limit (`1.0x`):** Calibrated to the 99th percentile of healthy laps. Anything above `1.0x` counts as an anomalous distance point.
        * **Validation:** **1.1–1.3%** healthy false-alarm rate on held-out 2025 Las Vegas GP laps; **0.765 ms/lap** inference; flagged **15–59%** of points on Max Verstappen’s 2024 Australian GP brake-failure DNF.
        """
    )

# Sidebar controls with descriptions
SCENARIO_INFO = {
    "Healthy Lap (Baseline)": {
        "short": "Normal baseline physics across all 4 signals.",
        "expect": "Expect a Nominal lap with a very low alarm rate (~0–5%) and peak score near or below 1.0x.",
        "what_changed": "No fault injected. Speed, Throttle, RPM, and LongAccel follow normal braking and acceleration zones.",
    },
    "Fault: Corner Brake Fade": {
        "short": "Simulates reduced braking efficiency in Turn 1 (points 90–160).",
        "expect": "Expect an Anomalous lap with localized spikes where speed stays too high while deceleration weakens.",
        "what_changed": "In distance points 90–160: Speed is raised, longitudinal deceleration is weakened, and throttle stays slightly higher.",
    },
    "Fault: Straight-Line Power Clipping": {
        "short": "Simulates hybrid/engine power loss on the back straight (points 180–250).",
        "expect": "Expect an Anomalous lap driven by a drop in both Speed and RPM where full acceleration is expected.",
        "what_changed": "In distance points 180–250: Speed and RPM are both reduced relative to normal full-throttle output.",
    },
    "Fault: RPM Sensor Drift": {
        "short": "Simulates a progressively drifting RPM sensor across the entire lap.",
        "expect": "Expect a very high Alarm Rate and huge Peak Score because RPM decouples from Speed/Throttle everywhere.",
        "what_changed": "Across points 0–499: RPM ramps upward linearly even though Speed and Throttle look completely normal.",
    },
}

st.sidebar.header("Telemetry Scenario")
scenario = st.sidebar.selectbox("Lap Profile", list(SCENARIO_INFO.keys()))
st.sidebar.caption(SCENARIO_INFO[scenario]["short"])

compound = st.sidebar.selectbox(
    "Tire Compound",
    ["HARD", "MEDIUM"],
    help="Selects the compound-specific per-position baseline scaler used by the PCA model.",
)
severity = st.sidebar.slider(
    "Fault Severity",
    min_value=0.5,
    max_value=2.0,
    value=1.0,
    step=0.1,
    help="Scales the magnitude of the injected fault (ignored for Healthy Lap).",
)

st.sidebar.markdown("---")
st.sidebar.markdown("**What to expect:**")
st.sidebar.caption(SCENARIO_INFO[scenario]["expect"])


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

# Main layout
col1, col2 = st.columns([2.1, 1])

with col1:
    st.subheader("500-Point Distance-Aligned Telemetry")
    st.caption(f"**Active input:** {SCENARIO_INFO[scenario]['what_changed']}")

    tab1, tab2, tab3 = st.tabs(["Speed & Throttle", "Engine RPM", "Longitudinal Accel (m/s²)"])
    with tab1:
        st.line_chart(
            {
                "Speed (km/h)": payload["speed"],
                "Throttle (%)": payload["throttle"],
            }
        )
        st.caption("Three braking zones (around points 110, 275, and 410) represent slow corners where speed and throttle drop together.")
    with tab2:
        st.line_chart({"RPM": payload["rpm"]})
        st.caption("Engine speed should track car speed and throttle. A steady upward ramp here signals **RPM Sensor Drift**.")
    with tab3:
        st.line_chart({"Longitudinal Accel (m/s²)": payload["long_accel"]})
        st.caption("Negative values are heavy braking; positive values are acceleration. Flatter negative spikes in a braking zone signal **Brake Fade**.")

    st.caption(f"Live API endpoint: `{API_URL}` · [OpenAPI / Swagger Docs](https://f1-telemetry-anomaly-detector.onrender.com/docs)")

with col2:
    st.subheader("Live Inference")
    if st.button("Run Anomaly Check", type="primary", use_container_width=True):
        with st.spinner("Calling Render API (first call after idle may take ~45s)..."):
            try:
                r = requests.post(API_URL, json=payload, timeout=90)
                r.raise_for_status()
                data = r.json()

                is_anom = data.get("is_anomalous_lap", False)
                alarm_rate = data.get("alarm_rate", 0) * 100
                peak_score = data.get("peak_combined_score", 0)

                st.metric("Lap Status", "Anomalous" if is_anom else "Nominal")
                st.metric(
                    "Alarm Rate",
                    f"{alarm_rate:.1f}%",
                    help="Percentage of the 500 distance points that exceeded the 1.0x empirical 99th-percentile control limit.",
                )
                st.metric(
                    "Peak Combined Score",
                    f"{peak_score:.2f}x",
                    help="Highest anomaly score on the lap expressed as a multiple of the 1.0x control limit.",
                )

                # Plain-English conclusion box
                st.markdown("---")
                st.markdown("**Conclusion**")
                if is_anom:
                    st.error(
                        f"The model flagged this **{compound}** lap as **anomalous**. "
                        f"**{alarm_rate:.1f}%** of the 500 distance points broke healthy physics limits, "
                        f"peaking at **{peak_score:.2f}×** the normal threshold. "
                        f"Because multivariate PCA checks how all 4 channels move *together*, even a fault in "
                        f"one channel (like RPM drifting while Speed looks fine) pushes the score far past `1.0x`."
                    )
                else:
                    st.success(
                        f"The model classified this **{compound}** lap as **nominal** (healthy). "
                        f"Only **{alarm_rate:.1f}%** of distance points crossed the limit, peaking at "
                        f"**{peak_score:.2f}×**—consistent with normal lap-to-lap variation."
                    )
            except Exception as exc:
                st.error(f"Request failed: {exc}")
    else:
        st.info(
            "Click **Run Anomaly Check** to send all 4 telemetry channels (500 points each) to the live FastAPI PCA model."
        )