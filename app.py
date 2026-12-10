# import sys
# sys.setrecursionlimit(5000)

# import joblib
# import numpy as np
# import pandas as pd
# import plotly.express as px
# import scipy.sparse  # Eagerly initialize scipy before joblib unpickling
# from sklearn.ensemble import ExtraTreesRegressor  # noqa: F401
# import streamlit as st


# st.set_page_config(
#     page_title="AIT511 | Household Appliance Energy Predictor",
#     layout="wide",
# )


# @st.cache_resource
# def load_artifacts():
#     bundle = joblib.load("models/final_extratrees_bundle.joblib")
#     leaderboard_df = pd.read_csv("reports/final_ablation_leaderboard.csv")
#     residuals_df = pd.read_csv("reports/final_test_residuals.csv")
#     return (
#         bundle["model"],
#         bundle["feature_cols"],
#         bundle["metrics"],
#         leaderboard_df,
#         residuals_df,
#     )


# model, feature_cols, metrics, leaderboard_df, residuals_df = load_artifacts()


# def build_rich_single_row(
#     date_str, lights, t1, rh1, t2, rh2, t3, rh3,
#     t_out, rh_out, press, windspeed, visibility, tdewpoint,
#     lag_1, lag_2, lag_3, lag_6, lag_144
# ):
#     """Reconstructs all causal + season-invariant features and selects the Top 30 pruned columns."""
#     dt = pd.to_datetime(date_str)
#     hour_float = dt.hour + dt.minute / 60.0
#     dow = dt.dayofweek

#     # Secondary room medians (T4-T9, RH_4-RH_9)
#     t_rooms = [t1, t2, t3, 20.8, 19.6, t_out + 0.5, 20.2, 22.0, 19.5]
#     rh_rooms = [rh1, rh2, rh3, 39.0, 50.9, 54.0, 35.4, 42.9, 41.5]
#     t_indoor_mean = float(np.mean(t_rooms))
#     rh_indoor_mean = float(np.mean(rh_rooms))

#     # Reconstruct strictly past 6-step sequence [t-6, t-5, t-4, t-3, t-2, t-1]
#     lag_4 = 0.5 * (lag_3 + lag_6)
#     lag_5 = 0.5 * (lag_4 + lag_6)
#     past_seq = np.array([lag_6, lag_5, lag_4, lag_3, lag_2, lag_1], dtype=float)

#     # Strictly causal exponentially weighted moving averages (EWMA)
#     ewm_30m = float(pd.Series(past_seq).ewm(span=3, adjust=False).mean().iloc[-1])
#     ewm_2h = float(
#         pd.Series(np.concatenate([[lag_144] * 6, past_seq]))
#         .ewm(span=12, adjust=False)
#         .mean()
#         .iloc[-1]
#     )
#     ewm_6h = float(
#         pd.Series(np.concatenate([[lag_144] * 30, past_seq]))
#         .ewm(span=36, adjust=False)
#         .mean()
#         .iloc[-1]
#     )

#     # Cooldown steps since last >150 Wh burst
#     high_indices = np.where(past_seq > 150)[0]
#     steps_since_burst = int(len(past_seq) - 1 - high_indices[-1]) if len(high_indices) > 0 else 12

#     full_row = {
#         "lights": lights,
#         "T1": t1, "RH_1": rh1,
#         "T2": t2, "RH_2": rh2,
#         "T3": t3, "RH_3": rh3,
#         "T4": 20.8, "RH_4": 39.0,
#         "T5": 19.6, "RH_5": 50.9,
#         "T6": t_out + 0.5, "RH_6": 54.0,
#         "T7": 20.2, "RH_7": 35.4,
#         "T8": 22.0, "RH_8": 42.9,
#         "T9": 19.5, "RH_9": 41.5,
#         "T_out": t_out, "Press_mm_hg": press, "RH_out": rh_out,
#         "Windspeed": windspeed, "Visibility": visibility, "Tdewpoint": tdewpoint,
#         "hour_sin": np.sin(2 * np.pi * hour_float / 24.0),
#         "hour_cos": np.cos(2 * np.pi * hour_float / 24.0),
#         "dow_sin": np.sin(2 * np.pi * dow / 7.0),
#         "dow_cos": np.cos(2 * np.pi * dow / 7.0),
#         "is_weekend": int(dow >= 5),
#         "is_evening_peak": int(18 <= dt.hour <= 21),
#         "T_indoor_mean": t_indoor_mean,
#         "RH_indoor_mean": rh_indoor_mean,
#         "T_diff_in_out": t_indoor_mean - t_out,
#         "T1_rel": t1 - t_indoor_mean,
#         "T2_rel": t2 - t_indoor_mean,
#         "T3_rel": t3 - t_indoor_mean,
#         "T4_rel": 20.8 - t_indoor_mean,
#         "T5_rel": 19.6 - t_indoor_mean,
#         "T6_rel": (t_out + 0.5) - t_indoor_mean,
#         "T7_rel": 20.2 - t_indoor_mean,
#         "T8_rel": 22.0 - t_indoor_mean,
#         "T9_rel": 19.5 - t_indoor_mean,
#         "RH_kitchen_excess": rh1 - rh_indoor_mean,
#         "RH_laundry_excess": rh3 - rh_indoor_mean,
#         "lights_on": int(lights > 0),
#         "lights_roll_mean_1h": float(lights),
#         "RH1_change_30m": 0.0,
#         "T1_change_30m": 0.0,
#         "app_lag_1": lag_1,
#         "app_lag_2": lag_2,
#         "app_lag_3": lag_3,
#         "app_lag_4": lag_4,
#         "app_lag_6": lag_6,
#         "app_lag_12": lag_6,
#         "app_lag_144": lag_144,
#         "app_vel_10m": lag_1 - lag_2,
#         "app_vel_20m": lag_1 - lag_3,
#         "app_same_slot_3d_mean": lag_144,
#         "app_roll_mean_1h": float(np.mean(past_seq)),
#         "app_roll_std_1h": float(np.std(past_seq, ddof=1)),
#         "app_roll_max_1h": float(np.max(past_seq)),
#         "app_roll_min_1h": float(np.min(past_seq)),
#         "app_roll_mean_3h": float(0.5 * (np.mean(past_seq) + lag_144)),
#         "app_ewm_30m": ewm_30m,
#         "app_ewm_2h": ewm_2h,
#         "app_ewm_6h": ewm_6h,
#         "steps_since_burst": steps_since_burst,
#     }
#     return pd.DataFrame([full_row])[feature_cols]


# # ==============================================================================
# # Header & Top Performance Banner
# # ==============================================================================
# st.title("Household Appliance Energy Consumption Prediction")
# st.markdown(
#     f"**AIT511 Machine Learning Project-II (Problem 4.7)** — Interactive 10-minute-ahead smart-home "
#     f"energy forecaster powered by a pruned **Extra Trees Regressor** (Top 30 causal EWMA, velocity & "
#     f"season-invariant spatial features) achieving **Test $R^2 = {metrics['test_r2']:.4f}$**, "
#     f"**Test RMSE = {metrics['test_rmse']:.2f} Wh**, and **Test MAE = {metrics['test_mae']:.2f} Wh**."
# )

# tab1, tab2, tab3 = st.tabs([
#     "Interactive Energy Forecaster",
#     "4-Stage Model Progression & Diagnostics",
#     "Methodology & Model Limitations",
# ])

# # ==============================================================================
# # TAB 1: Interactive Energy Forecaster
# # ==============================================================================
# with tab1:
#     st.subheader("1. Quick Household Operating Scenario Presets")
#     preset = st.radio(
#         "Select a household operating state (or adjust sliders manually below):",
#         [
#             "Custom / Default Evening",
#             "03:00 AM — Overnight Standby (Low Load)",
#             "08:30 AM — Morning Breakfast & Routine",
#             "18:30 PM — Peak Dinner Cooking & Laundry Burst",
#         ],
#         horizontal=True,
#     )

#     presets = {
#         "Custom / Default Evening": dict(
#             time="18:30", lights=10, lag_1=110, lag_2=80, lag_3=60, lag_6=60, lag_144=80,
#             t1=21.8, rh1=42.0, t2=20.8, rh2=40.5, t3=22.1, rh3=39.5, t_out=12.5, rh_out=72.0
#         ),
#         "03:00 AM — Overnight Standby (Low Load)": dict(
#             time="03:00", lights=0, lag_1=50, lag_2=50, lag_3=40, lag_6=50, lag_144=50,
#             t1=20.1, rh1=38.0, t2=19.2, rh2=39.0, t3=20.5, rh3=38.5, t_out=7.5, rh_out=85.0
#         ),
#         "08:30 AM — Morning Breakfast & Routine": dict(
#             time="08:30", lights=20, lag_1=140, lag_2=90, lag_3=60, lag_6=50, lag_144=120,
#             t1=21.5, rh1=43.5, t2=20.2, rh2=40.0, t3=21.0, rh3=39.0, t_out=10.0, rh_out=78.0
#         ),
#         "18:30 PM — Peak Dinner Cooking & Laundry Burst": dict(
#             time="18:30", lights=30, lag_1=340, lag_2=260, lag_3=120, lag_6=70, lag_144=210,
#             t1=23.4, rh1=49.5, t2=21.6, rh2=41.0, t3=23.8, rh3=46.0, t_out=14.0, rh_out=68.0
#         ),
#     }
#     p = presets[preset]

#     st.divider()
#     col1, col2, col3 = st.columns(3)

#     with col1:
#         st.markdown("**Past Smart-Meter Load (Causal Lags)**")
#         lag_1 = st.slider("10 min ago — lag_1 (Wh)", 10, 800, p["lag_1"], step=10)
#         lag_2 = st.slider("20 min ago — lag_2 (Wh)", 10, 800, p["lag_2"], step=10)
#         lag_3 = st.slider("30 min ago — lag_3 (Wh)", 10, 800, p["lag_3"], step=10)
#         lag_6 = st.slider("1 hour ago — lag_6 (Wh)", 10, 800, p["lag_6"], step=10)
#         lag_144 = st.slider("24 hours ago — lag_144 (Wh)", 10, 800, p["lag_144"], step=10)

#     with col2:
#         st.markdown("**Schedule & Primary Indoor Rooms**")
#         date_val = st.date_input("Date", value=pd.to_datetime("2016-05-15"))
#         time_val = st.time_input("Time of Day", value=pd.to_datetime(p["time"]).time())
#         lights = st.slider("Sub-metered Lights (Wh)", 0, 70, p["lights"], step=10)
#         t1 = st.slider("Kitchen Temp T1 (°C)", 16.0, 27.0, p["t1"], 0.1)
#         rh1 = st.slider("Kitchen Humidity RH_1 (%)", 25.0, 65.0, p["rh1"], 0.5)
#         t2 = st.slider



import sys
sys.setrecursionlimit(5000)

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor  # noqa: F401
import streamlit as st

st.set_page_config(page_title="AIT511 | Minimal Model Test", layout="centered")
st.title("AIT511 Appliance Energy Predictor (Minimal Verification)")

# 1. Load model bundle directly
with st.spinner("Loading model bundle..."):
    bundle = joblib.load("models/final_extratrees_bundle.joblib")

model = bundle["model"]
feature_cols = bundle["feature_cols"]
metrics = bundle.get("metrics", {})

st.success(f"Model loaded successfully! Expecting {len(feature_cols)} features.")
if metrics:
    st.write("Saved Bundle Metrics:", metrics)

# 2. Create a simple single-row sample using realistic median/active values
sample_values = {col: 60.0 for col in feature_cols}
sample_overrides = {
    "app_lag_1": 110.0,
    "app_ewm_30m": 95.0,
    "app_roll_max_1h": 140.0,
    "app_vel_10m": 20.0,
    "app_vel_20m": 35.0,
    "app_ewm_2h": 85.0,
    "app_roll_mean_1h": 80.0,
    "app_roll_std_1h": 25.0,
    "steps_since_burst": 4.0,
    "app_lag_2": 90.0,
    "hour_cos": -0.25,
    "hour_sin": -0.96,
    "lights": 10.0,
    "T1_rel": 0.8,
    "RH_kitchen_excess": 2.5,
}
for k, v in sample_overrides.items():
    if k in sample_values:
        sample_values[k] = v

X_sample = pd.DataFrame([sample_values])[feature_cols]

st.subheader("Sample Input Row (Top 10 Features)")
st.dataframe(X_sample.iloc[:, :10])

# 3. Predict on button click
if st.button("Run Test Prediction"):
    pred_wh = float(model.predict(X_sample)[0])
    st.metric("Predicted Appliance Consumption (10-min)", f"{pred_wh:.2f} Wh")