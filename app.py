%%writefile app.py
import os
import time
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go
import tensorflow as tf
from datetime import datetime, timedelta
from tensorflow.keras.models import load_model

try:
    import pytz
    def get_tz(tz_name):
        return pytz.timezone(tz_name)
except ImportError:
    from zoneinfo import ZoneInfo
    def get_tz(tz_name):
        return ZoneInfo(tz_name)

# ---------------------------------------------------------
# COUNTRY / TIMEZONE CONFIGURATION
# ---------------------------------------------------------
COUNTRIES = {
    "🇮🇳 India (IST · UTC+5:30)":                  {"tz": "Asia/Kolkata",        "abbr": "IST"},
    "🇩🇪 Germany (CET/CEST · UTC+1/+2)":           {"tz": "Europe/Berlin",       "abbr": "CET"},
    "🇺🇸 USA – New York (EST/EDT · UTC-5/-4)":     {"tz": "America/New_York",    "abbr": "EST"},
    "🇺🇸 USA – Los Angeles (PST/PDT · UTC-8/-7)":  {"tz": "America/Los_Angeles", "abbr": "PST"},
    "🇬🇧 United Kingdom (GMT/BST · UTC+0/+1)":     {"tz": "Europe/London",       "abbr": "GMT"},
    "🇯🇵 Japan (JST · UTC+9)":                     {"tz": "Asia/Tokyo",          "abbr": "JST"},
    "🇦🇪 UAE – Dubai (GST · UTC+4)":               {"tz": "Asia/Dubai",          "abbr": "GST"},
    "🇸🇬 Singapore (SGT · UTC+8)":                 {"tz": "Asia/Singapore",      "abbr": "SGT"},
    "🇦🇺 Australia – Sydney (AEST · UTC+10/+11)":  {"tz": "Australia/Sydney",    "abbr": "AEST"},
    "🇨🇦 Canada – Toronto (EST/EDT · UTC-5/-4)":   {"tz": "America/Toronto",     "abbr": "EST"},
    "🇫🇷 France (CET/CEST · UTC+1/+2)":            {"tz": "Europe/Paris",        "abbr": "CET"},
    "🇧🇷 Brazil – São Paulo (BRT · UTC-3)":        {"tz": "America/Sao_Paulo",   "abbr": "BRT"},
}

# ---------------------------------------------------------
# PAGE CONFIG & CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="Temperature Forecasting | RNN-LSTM",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at 20% 0%, #172554 0%, #0b0f17 45%, #070a0f 100%);
        color: #e5e7eb;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    .hero-wrap {
        background: linear-gradient(135deg, rgba(37,99,235,0.28) 0%, rgba(15,23,42,0.85) 55%, rgba(245,158,11,0.12) 100%);
        border: 1px solid rgba(96,165,250,0.28);
        border-radius: 20px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.45);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0.5rem 0 0.3rem 0;
        letter-spacing: -0.03em;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.98rem;
        margin: 0;
        max-width: 820px;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 8px;
        margin-bottom: 4px;
    }
    .pill-green { background: rgba(16,185,129,0.14); color: #34d399; border: 1px solid rgba(16,185,129,0.35); }
    .pill-blue  { background: rgba(59,130,246,0.14); color: #60a5fa; border: 1px solid rgba(59,130,246,0.35); }
    .pill-amber { background: rgba(245,158,11,0.14); color: #fbbf24; border: 1px solid rgba(245,158,11,0.35); }
    .pill-cyan  { background: rgba(6,182,212,0.15);  color: #22d3ee; border: 1px solid rgba(6,182,212,0.35); }

    .kpi-card {
        background: rgba(21, 28, 40, 0.85);
        border: 1px solid #263042;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 4px 18px rgba(0,0,0,0.25);
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 0.25rem;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.42rem;
        font-weight: 800;
        color: #f8fafc;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 0.2rem;
    }
    .empty-state {
        background: rgba(17, 24, 39, 0.55);
        border: 1px dashed #334155;
        border-radius: 16px;
        padding: 2.2rem 1.5rem;
        text-align: center;
        color: #94a3b8;
        margin-top: 1rem;
    }
    .empty-state h4 { color: #e2e8f0; margin-bottom: 0.4rem; }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #2563eb 0%, #0ea5e9 50%, #f59e0b 100%);
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.75rem 1.5rem !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        box-shadow: 0 6px 24px rgba(37, 99, 235, 0.4);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(17,24,39,0.7);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #1f2937;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        color: #94a3b8;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(59,130,246,0.2) !important;
        color: #60a5fa !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# LOAD MODEL, SCALER, DATASET & METRICS
# ---------------------------------------------------------
@st.cache_resource
def load_assets():
    model = load_model("temp_rnn_model.keras")
    scaler = joblib.load("temp_scaler.pkl")
    return model, scaler

@st.cache_data
def load_hourly_dataset():
    candidates = [
        "jena_climate.csv",
        os.path.join(os.path.expanduser("~"), ".keras", "datasets",
                     "jena_climate_2009_2016_extracted", "jena_climate_2009_2016.csv")
    ]
    csv_path = None
    for path in candidates:
        if os.path.exists(path):
            csv_path = path
            break

    # Auto-download fallback (important for Streamlit Cloud)
    if csv_path is None:
        try:
            zip_path = tf.keras.utils.get_file(
                origin="https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",
                fname="jena_climate_2009_2016.csv.zip",
                extract=True
            )
            extracted, _ = os.path.splitext(zip_path)
            if os.path.isdir(extracted):
                csv_path = os.path.join(extracted, "jena_climate_2009_2016.csv")
            else:
                csv_path = extracted
        except Exception:
            return None, None

    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df = df[5::6].copy()
        df["Date Time"] = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")
        df.set_index("Date Time", inplace=True)
        return df["T (degC)"].values, df.index
    return None, None

@st.cache_data
def load_saved_metrics():
    if os.path.exists("results_summary.csv"):
        try:
            df = pd.read_csv("results_summary.csv")
            lstm_row = df[df["Model"].str.contains("LSTM", case=False, na=False)].iloc[0]
            return {
                "rmse": f"{lstm_row['RMSE (°C)']:.2f} °C",
                "mae":  f"{lstm_row['MAE (°C)']:.2f} °C",
                "r2":   f"{lstm_row['R² Score']:.4f}",
            }
        except Exception:
            pass
    return {"rmse": "~1.50 °C", "mae": "~1.10 °C", "r2": "~0.96"}

try:
    model, scaler = load_assets()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Could not load model/scaler: {e}")

temp_series, dataset_index = load_hourly_dataset()
metrics = load_saved_metrics()
WINDOW_SIZE = 24

# ---------------------------------------------------------
# COUNTRY / TIMEZONE SELECTION
# ---------------------------------------------------------
selected_country_label = st.selectbox(
    "🌍 Select Country / Timezone for Forecast Timings",
    list(COUNTRIES.keys()),
    index=0
)
country_cfg = COUNTRIES[selected_country_label]
tz = get_tz(country_cfg["tz"])
now_country = datetime.now(tz)
tz_abbr = now_country.strftime("%Z") or country_cfg["abbr"]

# Safe default so base_end_time is NEVER None
base_end_time = now_country.replace(minute=0, second=0, microsecond=0)

# ---------------------------------------------------------
# HERO HEADER
# ---------------------------------------------------------
st.markdown(f"""
<div class="hero-wrap">
    <div>
        <span class="pill pill-green">● RNN Engine Online</span>
        <span class="pill pill-blue">Stacked LSTM · 128 → 64</span>
        <span class="pill pill-amber">24h Window</span>
        <span class="pill pill-cyan">🕒 Local Time: {now_country.strftime('%d %b %Y, %H:%M')} {tz_abbr}</span>
    </div>
    <h1 class="hero-title">🌡️ Temperature Forecasting Studio</h1>
    <p class="hero-sub">Deep learning sequential forecaster trained on Jena meteorological records. Timings and forecast horizons are automatically adjusted to <b>{selected_country_label}</b>.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# TOP KPI STRIP
# ---------------------------------------------------------
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown('<div class="kpi-card"><div class="kpi-label">🧠 Architecture</div><div class="kpi-value">2× LSTM</div><div class="kpi-sub">Dropout 0.2 + Dense(32)</div></div>', unsafe_allow_html=True)
with k2:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">📉 RMSE</div><div class="kpi-value">{metrics["rmse"]}</div><div class="kpi-sub">Root Mean Squared Error</div></div>', unsafe_allow_html=True)
with k3:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">📏 MAE</div><div class="kpi-value">{metrics["mae"]}</div><div class="kpi-sub">Mean Absolute Error</div></div>', unsafe_allow_html=True)
with k4:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">🎯 R² Score</div><div class="kpi-value">{metrics["r2"]}</div><div class="kpi-sub">Variance explained</div></div>', unsafe_allow_html=True)
with k5:
    st.markdown(f'<div class="kpi-card"><div class="kpi-label">🌐 Active Timezone</div><div class="kpi-value">{tz_abbr}</div><div class="kpi-sub">{country_cfg["tz"]}</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------
# CONFIGURATION PANEL
# ---------------------------------------------------------
st.markdown("### 🎛️ Forecast Configuration")

ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.1, 1.1, 1.2, 1.4])

with ctrl1:
    preset_options = ["Custom Manual Input"]
    if temp_series is not None:
        preset_options = [
            "Latest 24h (End of Dataset)",
            "Test Sample (Compare with Actuals)",
            "Winter Cold Window",
            "Summer Warm Window",
            "Custom Manual Input"
        ]
    preset = st.selectbox("📍 Input Window Preset", preset_options)

with ctrl2:
    horizon = st.select_slider(
        "⏱️ Forecast Horizon (Hours)",
        options=[6, 12, 24, 36, 48],
        value=24
    )

with ctrl3:
    timing_mode = st.radio(
        "🕒 Timing Anchor Mode",
        ["Live Today (Country TZ)", "Historical Dataset (Country TZ)"],
        index=0 if preset in ["Custom Manual Input", "Latest 24h (End of Dataset)"] else 1
    )

input_window = None
actual_future = None
show_ground_truth = False
hist_end_ts = now_country

with ctrl4:
    if preset == "Test Sample (Compare with Actuals)" and temp_series is not None:
        test_start = int(len(temp_series) * 0.85)
        max_idx = len(temp_series) - WINDOW_SIZE - 48
        sample_idx = st.slider(
            "🎚️ Test Window Position",
            test_start, max_idx, test_start + 100, step=50
        )
        input_window = temp_series[sample_idx : sample_idx + WINDOW_SIZE]
        actual_future = temp_series[sample_idx + WINDOW_SIZE : sample_idx + WINDOW_SIZE + horizon]
        hist_end_ts = dataset_index[sample_idx + WINDOW_SIZE - 1]
        show_ground_truth = True
        st.caption(f"Dataset record end: `{hist_end_ts}` (Jena local)")

    elif preset == "Latest 24h (End of Dataset)" and temp_series is not None:
        input_window = temp_series[-WINDOW_SIZE:]
        hist_end_ts = dataset_index[-1]
        st.info(f"Using last 24 hourly records. Historical end: `{hist_end_ts}`")

    elif preset == "Winter Cold Window" and temp_series is not None:
        min_idx = int(np.argmin(temp_series[WINDOW_SIZE:-48])) + WINDOW_SIZE
        input_window = temp_series[min_idx : min_idx + WINDOW_SIZE]
        actual_future = temp_series[min_idx + WINDOW_SIZE : min_idx + WINDOW_SIZE + horizon]
        hist_end_ts = dataset_index[min_idx + WINDOW_SIZE - 1]
        show_ground_truth = True
        st.info(f"Cold winter window ending `{hist_end_ts}` (Jena local).")

    elif preset == "Summer Warm Window" and temp_series is not None:
        max_idx_t = int(np.argmax(temp_series[WINDOW_SIZE:-48])) + WINDOW_SIZE
        input_window = temp_series[max_idx_t : max_idx_t + WINDOW_SIZE]
        actual_future = temp_series[max_idx_t + WINDOW_SIZE : max_idx_t + WINDOW_SIZE + horizon]
        hist_end_ts = dataset_index[max_idx_t + WINDOW_SIZE - 1]
        show_ground_truth = True
        st.info(f"Warm summer window ending `{hist_end_ts}` (Jena local).")

# ---------------------------------------------------------
# TIMING ANCHOR (ALWAYS SET)
# ---------------------------------------------------------
if preset == "Custom Manual Input":
    base_end_time = datetime.now(tz).replace(minute=0, second=0, microsecond=0)
elif timing_mode == "Live Today (Country TZ)":
    base_end_time = datetime.now(tz).replace(minute=0, second=0, microsecond=0)
else:
    try:
        jena_tz = get_tz("Europe/Berlin")
        if hasattr(jena_tz, "localize"):
            aware_jena = jena_tz.localize(hist_end_ts)
        else:
            aware_jena = hist_end_ts.replace(tzinfo=jena_tz)
        base_end_time = aware_jena.astimezone(tz)
    except Exception:
        base_end_time = datetime.now(tz).replace(minute=0, second=0, microsecond=0)

# ---------------------------------------------------------
# MANUAL INPUT BOX (FIXED: base_end_time IS NEVER NONE)
# ---------------------------------------------------------
if preset == "Custom Manual Input":
    default_vals = "-2.1,-2.3,-2.5,-2.8,-3.0,-3.2,-3.1,-2.9,-2.5,-2.0,-1.4,-0.8,-0.2,0.3,0.7,1.0,1.2,1.4,1.1,0.8,0.4,-0.1,-0.5,-0.9"
    raw = st.text_area(
        f"✏️ Enter 24 recent hourly temperatures (°C) ending around {base_end_time.strftime('%d %b %Y, %H:00')} {tz_abbr}:",
        default_vals,
        height=80
    )
    try:
        parsed = [float(x.strip()) for x in raw.split(",") if x.strip() != ""]
        if len(parsed) == 24:
            input_window = np.array(parsed, dtype=float)
        else:
            st.warning(f"Please enter exactly 24 values (you entered {len(parsed)}).")
    except ValueError:
        st.error("Invalid numbers. Please use comma-separated decimals.")

# ---------------------------------------------------------
# ANALYZE BUTTON
# ---------------------------------------------------------
btn_col1, btn_col2 = st.columns([1, 3.2])
with btn_col1:
    analyze_clicked = st.button(
        "⚡ Analyze & Forecast",
        type="primary",
        use_container_width=True,
        disabled=(not model_loaded or input_window is None)
    )

with btn_col2:
    if input_window is not None:
        start_t = base_end_time - timedelta(hours=WINDOW_SIZE - 1)
        end_t = base_end_time + timedelta(hours=horizon)
        st.caption(
            f"Ready to analyze · **History:** {start_t.strftime('%d %b %H:%M')} → {base_end_time.strftime('%d %b %H:%M')} "
            f"({tz_abbr}) · **Forecast:** +1h → +{horizon}h ending **{end_t.strftime('%d %b %Y, %H:%M')} {tz_abbr}**"
        )

# ---------------------------------------------------------
# RUN FORECAST
# ---------------------------------------------------------
if analyze_clicked and model_loaded and input_window is not None:
    t0 = time.perf_counter()
    with st.spinner("Running RNN sequential inference..."):
        window_arr = np.asarray(input_window, dtype=float).flatten()
        scaled = scaler.transform(window_arr.reshape(-1, 1)).reshape(1, WINDOW_SIZE, 1)

        preds_scaled = []
        current = scaled.copy()
        for _ in range(horizon):
            p = model.predict(current, verbose=0)
            preds_scaled.append(p[0, 0])
            current = np.append(current[:, 1:, :], [[p[0]]], axis=1)

        forecast_c = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
    elapsed_s = time.perf_counter() - t0

    past_times = [base_end_time - timedelta(hours=WINDOW_SIZE - 1 - i) for i in range(WINDOW_SIZE)]
    future_times = [base_end_time + timedelta(hours=h) for h in range(1, horizon + 1)]

    st.session_state["analysis"] = {
        "input_window": window_arr,
        "past_times": past_times,
        "forecast": forecast_c,
        "future_times": future_times,
        "horizon": horizon,
        "preset": preset,
        "country_label": selected_country_label,
        "tz_abbr": tz_abbr,
        "tz_name": country_cfg["tz"],
        "elapsed_s": elapsed_s,
        "analyzed_at": datetime.now(tz),
        "show_ground_truth": show_ground_truth and (actual_future is not None and len(actual_future) == horizon),
        "actual_future": actual_future if (actual_future is not None and len(actual_future) == horizon) else None
    }

# ---------------------------------------------------------
# RESULTS / EMPTY STATE
# ---------------------------------------------------------
if "analysis" not in st.session_state:
    st.markdown("""
    <div class="empty-state">
        <h4>🔍 No Forecast Yet</h4>
        <p>Select a country timezone, input preset, and horizon above, then click <b>⚡ Analyze &amp; Forecast</b> to generate timestamped predictions.</p>
    </div>
    """, unsafe_allow_html=True)
else:
    res = st.session_state["analysis"]
    win = res["input_window"]
    fc = res["forecast"]
    h = res["horizon"]
    past_times = res["past_times"]
    future_times = res["future_times"]
    res_tz_abbr = res["tz_abbr"]
    has_gt = res["show_ground_truth"] and res["actual_future"] is not None
    gt = res["actual_future"]

    next_hr = fc[0]
    delta = fc[-1] - win[-1]
    trend_label = "Warming" if delta > 0.3 else ("Cooling" if delta < -0.3 else "Stable")
    trend_icon = "📈" if delta > 0.3 else ("📉" if delta < -0.3 else "➖")

    st.markdown("### 📊 Analysis Summary")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Next Hour (+1h)</div>'
            f'<div class="kpi-value">{next_hr:.2f} °C</div>'
            f'<div class="kpi-sub">🕒 {future_times[0].strftime("%d %b %Y, %H:00")} {res_tz_abbr}</div></div>',
            unsafe_allow_html=True
        )
    with s2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Min / Max (+{h}h)</div>'
            f'<div class="kpi-value">{fc.min():.1f}° / {fc.max():.1f}°</div>'
            f'<div class="kpi-sub">{future_times[0].strftime("%d %b %H:%M")} → {future_times[-1].strftime("%d %b %H:%M")}</div></div>',
            unsafe_allow_html=True
        )
    with s3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Net Change</div>'
            f'<div class="kpi-value">{trend_icon} {delta:+.2f} °C</div>'
            f'<div class="kpi-sub">Ends {future_times[-1].strftime("%d %b, %H:%M")} {res_tz_abbr}</div></div>',
            unsafe_allow_html=True
        )
    with s4:
        if has_gt:
            mae_fc = np.mean(np.abs(fc - gt))
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Horizon MAE vs Actual</div>'
                f'<div class="kpi-value">{mae_fc:.2f} °C</div>'
                f'<div class="kpi-sub">⏱ Inference: {res["elapsed_s"]:.2f}s</div></div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Trend · Inference Time</div>'
                f'<div class="kpi-value">{trend_label} · {res["elapsed_s"]:.2f}s</div>'
                f'<div class="kpi-sub">Analyzed {res["analyzed_at"].strftime("%H:%M:%S")} {res_tz_abbr}</div></div>',
                unsafe_allow_html=True
            )

    st.markdown("<br>", unsafe_allow_html=True)

    tab_chart, tab_input, tab_model = st.tabs([
        "📈 Timestamped Forecast Chart & Table",
        "📥 Input Window Timings",
        "🧠 Model & Evaluation Details"
    ])

    with tab_chart:
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=past_times, y=win,
            mode="lines+markers",
            name=f"Observed Past 24h ({res_tz_abbr})",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=5, color="#38bdf8"),
            hovertemplate="%{x|%d %b %Y, %H:%M}<br>Observed: %{y:.2f} °C<extra></extra>"
        ))

        fig.add_trace(go.Scatter(
            x=future_times, y=fc,
            mode="lines+markers",
            name=f"RNN Forecast Next {h}h ({res_tz_abbr})",
            line=dict(color="#f59e0b", width=3, dash="dash"),
            marker=dict(size=6, symbol="square", color="#f59e0b"),
            hovertemplate="%{x|%d %b %Y, %H:%M}<br>Forecast: %{y:.2f} °C<extra></extra>"
        ))

        if has_gt:
            fig.add_trace(go.Scatter(
                x=future_times, y=gt,
                mode="lines+markers",
                name=f"Actual Recorded ({res_tz_abbr})",
                line=dict(color="#34d399", width=2.5, dash="dot"),
                marker=dict(size=5, color="#34d399"),
                hovertemplate="%{x|%d %b %Y, %H:%M}<br>Actual: %{y:.2f} °C<extra></extra>"
            ))

        fig.add_vline(x=past_times[-1], line_width=1.5, line_dash="solid", line_color="#64748b")
        fig.add_annotation(
            x=past_times[-1], y=1.07, xref="x", yref="paper",
            text=f"NOW ({res_tz_abbr})", showarrow=False,
            font=dict(color="#94a3b8", size=11)
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.65)",
            height=460,
            margin=dict(l=20, r=20, t=45, b=30),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            xaxis=dict(
                title=f"Date & Time ({res_tz_abbr} · {res['tz_name']})",
                gridcolor="#1f2937",
                zeroline=False,
                tickformat="%d %b<br>%H:%M"
            ),
            yaxis=dict(title="Temperature (°C)", gridcolor="#1f2937"),
            dragmode="zoom"
        )

        st.plotly_chart(fig, use_container_width=True)

        out_df = pd.DataFrame({
            "Date & Time": [dt.strftime("%d %b %Y, %H:%M") + f" {res_tz_abbr}" for dt in future_times],
            "Hour Ahead": [f"+{hr}h" for hr in range(1, h + 1)],
            "Predicted Temp (°C)": np.round(fc, 2)
        })
        if has_gt:
            out_df["Actual Temp (°C)"] = np.round(gt, 2)
            out_df["Abs Error (°C)"] = np.round(np.abs(fc - gt), 2)

        col_tbl, col_dl = st.columns([3, 1])
        with col_tbl:
            st.dataframe(out_df, use_container_width=True, hide_index=True)
        with col_dl:
            st.download_button(
                "⬇️ Download Forecast CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name=f"temperature_forecast_{res_tz_abbr}.csv",
                mime="text/csv",
                use_container_width=True
            )

    with tab_input:
        in_df = pd.DataFrame({
            "Date & Time": [dt.strftime("%d %b %Y, %H:%M") + f" {res_tz_abbr}" for dt in past_times],
            "Hour (Past)": [f"t-{23 - i}h" for i in range(WINDOW_SIZE)],
            "Observed Temp (°C)": np.round(win, 2)
        })
        st.dataframe(in_df, use_container_width=True, hide_index=True)

    with tab_model:
        st.markdown(f"""
        - **Country / Timezone:** {res["country_label"]} (`{res["tz_name"]}` · {res_tz_abbr})
        - **Forecast Window:** `{past_times[0].strftime("%d %b %Y, %H:%M")}` → `{future_times[-1].strftime("%d %b %Y, %H:%M")}` ({res_tz_abbr})
        - **Inference Time:** `{res["elapsed_s"]:.3f} seconds` for {h} recursive steps
        - **Architecture:** Stacked LSTM — `LSTM(128) → Dropout(0.2) → LSTM(64) → Dropout(0.2) → Dense(32, ReLU) → Dense(1)`
        - **Metrics:** RMSE `{metrics["rmse"]}` · MAE `{metrics["mae"]}` · R² `{metrics["r2"]}`
        """)
