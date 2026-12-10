import glob
import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="AIT511 | Household Appliance Energy Predictor",
    layout="wide",
)


# ==============================================================================
# 1. Preprocessing & Causal Feature Engineering Pipeline
# ==============================================================================
class CausalEnergyFeaturePipeline:
    """
    Deterministic, leakage-free preprocessing & feature engineering pipeline.
    Transforms raw household smart-meter lags, indoor room sensors, schedule,
    and weather inputs into the exact Top-30 pruned feature vector expected by
    the trained Extra Trees Regressor.
    """

    def __init__(self, selected_features):
        self.selected_features = list(selected_features)

    def transform_single(
        self,
        date_str,
        lights,
        t1, rh1, t2, rh2, t3, rh3,
        t_out, rh_out, press, windspeed, visibility, tdewpoint,
        lag_1, lag_2, lag_3, lag_6, lag_144,
    ):
        dt = pd.to_datetime(date_str)
        hour_float = dt.hour + dt.minute / 60.0
        dow = dt.dayofweek

        # House-wide indoor averages & season-invariant spatial deviations
        t_rooms = [t1, t2, t3, 20.8, 19.6, t_out + 0.5, 20.2, 22.0, 19.5]
        rh_rooms = [rh1, rh2, rh3, 39.0, 50.9, 54.0, 35.4, 42.9, 41.5]
        t_indoor_mean = float(np.mean(t_rooms))
        rh_indoor_mean = float(np.mean(rh_rooms))

        # Reconstruct strictly causal past 6-step sequence [t-6 .. t-1]
        lag_4 = 0.5 * (lag_3 + lag_6)
        lag_5 = 0.5 * (lag_4 + lag_6)
        past_seq = np.array([lag_6, lag_5, lag_4, lag_3, lag_2, lag_1], dtype=float)

        # Multi-horizon exponentially weighted moving averages (EWMA)
        ewm_30m = float(pd.Series(past_seq).ewm(span=3, adjust=False).mean().iloc[-1])
        ewm_2h = float(
            pd.Series(np.concatenate([[lag_144] * 6, past_seq]))
            .ewm(span=12, adjust=False)
            .mean()
            .iloc[-1]
        )
        ewm_6h = float(
            pd.Series(np.concatenate([[lag_144] * 30, past_seq]))
            .ewm(span=36, adjust=False)
            .mean()
            .iloc[-1]
        )

        # Cooldown steps since last high-load burst (>150 Wh)
        high_indices = np.where(past_seq > 150)[0]
        steps_since_burst = (
            int(len(past_seq) - 1 - high_indices[-1]) if len(high_indices) > 0 else 12
        )

        engineered = {
            "lights": lights,
            "T1": t1, "RH_1": rh1,
            "T2": t2, "RH_2": rh2,
            "T3": t3, "RH_3": rh3,
            "T4": 20.8, "RH_4": 39.0,
            "T5": 19.6, "RH_5": 50.9,
            "T6": t_out + 0.5, "RH_6": 54.0,
            "T7": 20.2, "RH_7": 35.4,
            "T8": 22.0, "RH_8": 42.9,
            "T9": 19.5, "RH_9": 41.5,
            "T_out": t_out, "Press_mm_hg": press, "RH_out": rh_out,
            "Windspeed": windspeed, "Visibility": visibility, "Tdewpoint": tdewpoint,
            "hour_sin": np.sin(2 * np.pi * hour_float / 24.0),
            "hour_cos": np.cos(2 * np.pi * hour_float / 24.0),
            "dow_sin": np.sin(2 * np.pi * dow / 7.0),
            "dow_cos": np.cos(2 * np.pi * dow / 7.0),
            "is_weekend": int(dow >= 5),
            "is_evening_peak": int(18 <= dt.hour <= 21),
            "T_indoor_mean": t_indoor_mean,
            "RH_indoor_mean": rh_indoor_mean,
            "T_diff_in_out": t_indoor_mean - t_out,
            "T1_rel": t1 - t_indoor_mean,
            "T2_rel": t2 - t_indoor_mean,
            "T3_rel": t3 - t_indoor_mean,
            "T4_rel": 20.8 - t_indoor_mean,
            "T5_rel": 19.6 - t_indoor_mean,
            "T6_rel": (t_out + 0.5) - t_indoor_mean,
            "T7_rel": 20.2 - t_indoor_mean,
            "T8_rel": 22.0 - t_indoor_mean,
            "T9_rel": 19.5 - t_indoor_mean,
            "RH_kitchen_excess": rh1 - rh_indoor_mean,
            "RH_laundry_excess": rh3 - rh_indoor_mean,
            "lights_on": int(lights > 0),
            "lights_roll_mean_1h": float(lights),
            "RH1_change_30m": 0.0,
            "T1_change_30m": 0.0,
            "app_lag_1": lag_1,
            "app_lag_2": lag_2,
            "app_lag_3": lag_3,
            "app_lag_4": lag_4,
            "app_lag_6": lag_6,
            "app_lag_12": lag_6,
            "app_lag_144": lag_144,
            "app_vel_10m": lag_1 - lag_2,
            "app_vel_20m": lag_1 - lag_3,
            "app_same_slot_3d_mean": lag_144,
            "app_roll_mean_1h": float(np.mean(past_seq)),
            "app_roll_std_1h": float(np.std(past_seq, ddof=1)),
            "app_roll_max_1h": float(np.max(past_seq)),
            "app_roll_min_1h": float(np.min(past_seq)),
            "app_roll_mean_3h": float(0.5 * (np.mean(past_seq) + lag_144)),
            "app_ewm_30m": ewm_30m,
            "app_ewm_2h": ewm_2h,
            "app_ewm_6h": ewm_6h,
            "steps_since_burst": steps_since_burst,
        }
        return pd.DataFrame([engineered])[self.selected_features]


# ==============================================================================
# 2. Load Trained Model & Diagnostic Reports
# ==============================================================================
def resolve_artifact_path(filename, default_rel_path):
    if os.path.exists(default_rel_path):
        return default_rel_path
    matches = glob.glob(f"**/{filename}", recursive=True)
    return matches[0] if matches else None


@st.cache_resource
def load_solution():
    bundle_path = resolve_artifact_path(
        "final_extratrees_bundle.joblib", "models/final_extratrees_bundle.joblib"
    )
    if not bundle_path:
        raise FileNotFoundError("Missing 'models/final_extratrees_bundle.joblib'.")

    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1  # Prevent thread contention in cloud containers

    feature_cols = bundle["feature_cols"]
    metrics = bundle.get(
        "metrics",
        {
            "val_mae": 24.696,
            "val_rmse": 55.640,
            "val_r2": 0.6095,
            "test_mae": 24.873,
            "test_rmse": 57.683,
            "test_r2": 0.6003,
        },
    )
    pipeline = CausalEnergyFeaturePipeline(feature_cols)

    lb_path = resolve_artifact_path(
        "final_ablation_leaderboard.csv", "reports/final_ablation_leaderboard.csv"
    )
    if lb_path:
        leaderboard_df = pd.read_csv(lb_path)
    else:
        leaderboard_df = pd.DataFrame([
            {"Stage": "Stage 1: Exogenous Baseline (42 feats)", "Model": "OLS Linear Regression", "Val_MAE": 54.695, "Val_RMSE": 87.228, "Val_R2": 0.1057, "Test_RMSE": None, "Test_R2": None},
            {"Stage": "Stage 1: Exogenous Baseline (42 feats)", "Model": "Random Forest (Raw Temps)", "Val_MAE": 50.599, "Val_RMSE": 91.396, "Val_R2": 0.0182, "Test_RMSE": None, "Test_R2": None},
            {"Stage": "Stage 1: Exogenous Baseline (42 feats)", "Model": "Ridge Regression (L2, alpha=500)", "Val_MAE": 50.402, "Val_RMSE": 84.911, "Val_R2": 0.1526, "Test_RMSE": 84.275, "Test_R2": 0.1399},
            {"Stage": "Stage 2: Causal Lags + Spatial Anomalies (59 feats)", "Model": "Ridge Regression (L2, alpha=300)", "Val_MAE": 27.642, "Val_RMSE": 59.468, "Val_R2": 0.5653, "Test_RMSE": 60.593, "Test_R2": 0.5564},
            {"Stage": "Stage 2: GMM Regime-Switching MoE (59 feats)", "Model": "Soft Probability-Weighted MoE RF", "Val_MAE": 29.543, "Val_RMSE": 59.447, "Val_R2": 0.5656, "Test_RMSE": 64.674, "Test_R2": 0.4946},
            {"Stage": "Stage 3: Stationary Tree Ensembles (59 feats)", "Model": "Random Forest Regressor", "Val_MAE": 26.471, "Val_RMSE": 56.869, "Val_R2": 0.6025, "Test_RMSE": 60.432, "Test_R2": 0.5587},
            {"Stage": "Stage 3: Stationary Tree Ensembles (59 feats)", "Model": "Extra Trees Regressor (59 feats)", "Val_MAE": 26.350, "Val_RMSE": 56.819, "Val_R2": 0.6031, "Test_RMSE": 59.789, "Test_R2": 0.5681},
            {"Stage": "Stage 4: Multi-Horizon EWMA + Pruned Top 30 Feats", "Model": "Extra Trees Regressor (Pruned Top 30)", "Val_MAE": 24.696, "Val_RMSE": 55.640, "Val_R2": 0.6095, "Test_RMSE": 57.683, "Test_R2": 0.6003},
        ])

    res_path = resolve_artifact_path(
        "final_test_residuals.csv", "reports/final_test_residuals.csv"
    )
    residuals_df = pd.read_csv(res_path) if res_path else None

    return model, pipeline, feature_cols, metrics, leaderboard_df, residuals_df


model, feature_pipeline, feature_cols, metrics, leaderboard_df, residuals_df = load_solution()


# ==============================================================================
# Header & Performance Summary
# ==============================================================================
st.title("Household Appliance Energy Consumption Prediction")
st.markdown(
    f"**AIT511 Machine Learning Project-II (Problem 4.7)** | Selected Model: **Pruned Extra Trees Regressor (Top 30 Features)** "
    f"| **Test $R^2 = {metrics['test_r2']:.4f}$** | **Test RMSE = {metrics['test_rmse']:.2f} Wh** | **Test MAE = {metrics['test_mae']:.2f} Wh**"
)

tab1, tab2, tab3 = st.tabs([
    "1. Interactive Energy Forecaster",
    "2. Model Comparison, Feature Importance & Residuals",
    "3. Problem Statement, Intended Use & Limitations",
])


# ==============================================================================
# TAB 1: Intuitive Input Interface & Prediction Display
# ==============================================================================
with tab1:
    st.subheader("Select a Household Scenario Preset or Customize Sensor Inputs")
    preset = st.radio(
        "Quick Operating Scenario:",
        [
            "18:30 PM — Peak Dinner Cooking & Laundry Burst",
            "03:00 AM — Overnight Standby (Low Load)",
            "08:30 AM — Morning Breakfast & Routine",
            "Custom Manual Configuration",
        ],
        horizontal=True,
    )

    presets = {
        "18:30 PM — Peak Dinner Cooking & Laundry Burst": dict(
            time="18:30", lights=30, lag_1=340, lag_2=260, lag_3=120, lag_6=70, lag_144=210,
            t1=23.4, rh1=49.5, t2=21.6, rh2=41.0, t3=23.8, rh3=46.0, t_out=14.0, rh_out=68.0
        ),
        "03:00 AM — Overnight Standby (Low Load)": dict(
            time="03:00", lights=0, lag_1=50, lag_2=50, lag_3=40, lag_6=50, lag_144=50,
            t1=20.1, rh1=38.0, t2=19.2, rh2=39.0, t3=20.5, rh3=38.5, t_out=7.5, rh_out=85.0
        ),
        "08:30 AM — Morning Breakfast & Routine": dict(
            time="08:30", lights=20, lag_1=140, lag_2=90, lag_3=60, lag_6=50, lag_144=120,
            t1=21.5, rh1=43.5, t2=20.2, rh2=40.0, t3=21.0, rh3=39.0, t_out=10.0, rh_out=78.0
        ),
        "Custom Manual Configuration": dict(
            time="14:00", lights=10, lag_1=90, lag_2=80, lag_3=70, lag_6=60, lag_144=80,
            t1=21.5, rh1=41.0, t2=20.5, rh2=40.0, t3=21.2, rh3=39.0, t_out=13.0, rh_out=70.0
        ),
    }
    p = presets[preset]

    st.divider()
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**A. Past Smart-Meter Load (Causal Lags)**")
        lag_1 = st.slider("10 min ago — lag_1 (Wh)", 10, 800, p["lag_1"], step=10)
        lag_2 = st.slider("20 min ago — lag_2 (Wh)", 10, 800, p["lag_2"], step=10)
        lag_3 = st.slider("30 min ago — lag_3 (Wh)", 10, 800, p["lag_3"], step=10)
        lag_6 = st.slider("1 hour ago — lag_6 (Wh)", 10, 800, p["lag_6"], step=10)
        lag_144 = st.slider("24 hours ago — lag_144 (Wh)", 10, 800, p["lag_144"], step=10)

    with col2:
        st.markdown("**B. Schedule & Indoor Room Sensors**")
        date_val = st.date_input("Date", value=pd.to_datetime("2016-05-15"))
        time_val = st.time_input("Time of Day", value=pd.to_datetime(p["time"]).time())
        lights = st.slider("Sub-metered Lights (Wh)", 0, 70, p["lights"], step=10)
        t1 = st.slider("Kitchen Temp T1 (°C)", 16.0, 27.0, p["t1"], 0.1)
        rh1 = st.slider("Kitchen Humidity RH_1 (%)", 25.0, 65.0, p["rh1"], 0.5)
        t2 = st.slider("Living Room Temp T2 (°C)", 16.0, 30.0, p["t2"], 0.1)
        rh2 = st.slider("Living Room Humidity RH_2 (%)", 20.0, 60.0, p["rh2"], 0.5)
        t3 = st.slider("Laundry Temp T3 (°C)", 17.0, 29.0, p["t3"], 0.1)
        rh3 = st.slider("Laundry Humidity RH_3 (%)", 28.0, 55.0, p["rh3"], 0.5)

    with col3:
        st.markdown("**C. Outdoor Weather (Chievres Station)**")
        t_out = st.slider("Outdoor Temp T_out (°C)", -5.0, 27.0, p["t_out"], 0.5)
        rh_out = st.slider("Outdoor Humidity RH_out (%)", 24.0, 100.0, p["rh_out"], 1.0)
        press = st.slider("Atmospheric Pressure (mm Hg)", 729.0, 773.0, 755.5, 0.5)
        windspeed = st.slider("Windspeed (m/s)", 0.0, 14.0, 4.0, 0.5)
        visibility = st.slider("Visibility (km)", 1.0, 66.0, 40.0, 1.0)
        tdewpoint = st.slider("Dewpoint Temp (°C)", -7.0, 16.0, 6.0, 0.5)

    # Run Preprocessing Pipeline -> Top 30 Features
    X_processed = feature_pipeline.transform_single(
        f"{date_val} {time_val}",
        lights,
        t1, rh1, t2, rh2, t3, rh3,
        t_out, rh_out, press, windspeed, visibility, tdewpoint,
        lag_1, lag_2, lag_3, lag_6, lag_144,
    )

    # Compute Ensemble Mean Prediction & Across-Tree Uncertainty (350 trees)
    tree_preds = np.array([tree.predict(X_processed.values)[0] for tree in model.estimators_])
    pred_wh = float(np.mean(tree_preds))
    pred_std = float(np.std(tree_preds))
    delta_wh = pred_wh - lag_1

    st.divider()
    st.subheader("Forecast Output")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Next-10-Min Load", f"{pred_wh:.1f} Wh", delta=f"{delta_wh:+.1f} Wh vs lag_1")
    m2.metric("Ensemble Spread (±1 SD)", f"±{pred_std:.1f} Wh", help="Standard deviation across all 350 randomized trees")
    m3.metric("Equivalent Average Power", f"{pred_wh * 6:.0f} W")
    regime = (
        "Standby / Baseline (<75 Wh)"
        if pred_wh < 75
        else ("Moderate Active Load (75–150 Wh)" if pred_wh < 150 else "High Appliance Burst (>150 Wh)")
    )
    m4.metric("Operating Regime", regime)

    with st.expander("Inspect Engineered Top-30 Pipeline Output Vector"):
        st.dataframe(X_processed, width="stretch")


# ==============================================================================
# TAB 2: Model Comparison, Feature Importance & Residual Plots
# ==============================================================================
with tab2:
    st.subheader("4-Stage Ablation & Model Comparison Leaderboard")
    st.dataframe(leaderboard_df, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig_bar = px.bar(
            leaderboard_df,
            x="Val_RMSE",
            y="Model",
            color="Stage",
            orientation="h",
            title="Validation RMSE Across Engineering Stages (Lower is Better)",
            text_auto=".2f",
        )
        fig_bar.update_layout(yaxis={"categoryorder": "total descending"})
        st.plotly_chart(fig_bar, width="stretch")

    with c2:
        imp_df = (
            pd.DataFrame({"Feature": feature_cols, "Gini_Importance": model.feature_importances_})
            .sort_values("Gini_Importance", ascending=False)
            .head(15)
        )
        fig_imp = px.bar(
            imp_df,
            x="Gini_Importance",
            y="Feature",
            orientation="h",
            title="Top 15 Predictors by Extra Trees Feature Importance",
            text_auto=".3f",
        )
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_imp, width="stretch")

    if residuals_df is not None:
        st.divider()
        st.subheader("Held-Out Test Set Residual Diagnostics (May 2016 Unseen Split)")
        r1, r2 = st.columns(2)
        with r1:
            sample_res = residuals_df.sample(min(1500, len(residuals_df)), random_state=42)
            fig_res = px.scatter(
                sample_res,
                x="y_pred",
                y="residual",
                opacity=0.45,
                title="Residuals (Actual - Predicted) vs. Predicted Load (Wh)",
                labels={"y_pred": "Predicted Consumption (Wh)", "residual": "Residual (Wh)"},
            )
            fig_res.add_hline(y=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig_res, width="stretch")

        with r2:
            fig_hist = px.histogram(
                residuals_df,
                x="residual",
                nbins=60,
                title="Distribution of Test Prediction Errors (Wh)",
                labels={"residual": "Residual: Actual - Predicted (Wh)"},
            )
            fig_hist.add_vline(x=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig_hist, width="stretch")


# ==============================================================================
# TAB 3: Problem Statement, Intended Use & Limitations
# ==============================================================================
with tab3:
    st.subheader("Problem Statement, Intended Use & Model Limitations")
    st.markdown("""
    ### 1. Problem Formulation
    Residential electricity consumption exhibits sharp, non-linear spikes driven by occupant routines (cooking, laundry, dishwashing) and indoor-outdoor thermal gradients. Using the **UCI Appliances Energy Prediction** dataset (`19,735` observations at `10-minute` resolution across `137 days`), this system predicts next-interval household appliance energy consumption (`Wh`) strictly from past smart-meter readings, indoor room environmental sensors (`T1`–`T9`, `RH_1`–`RH_9`), sub-metered lighting, and local weather telemetry.

    ### 2. Intended Use
    * **Home Energy Management Systems (HEMS):** Short-horizon (`10-minute`) peak-load early warning to schedule battery storage discharge or defer flexible loads (EV chargers, water heaters).
    * **Demand-Response & Smart-Grid Analytics:** Identifying transitions between passive standby (`~50–60 Wh`) and active multi-appliance bursts (`>150 Wh`).

    ### 3. Preprocessing & Modeling Pipeline Summary
    * **Zero-Leakage Chronological Validation:** Sequential `70% Train / 15% Validation / 15% Test` split (`Jan 11 – May 27, 2016`), dropping synthetic uniform noise columns (`rv1`, `rv2`).
    * **Causal & Season-Invariant Feature Engineering:** Combines past-only target lags (`lag_1`..`lag_144`), exponentially weighted moving averages (`app_ewm_30m`, `app_ewm_2h`), burst velocity (`app_vel_10m`), post-burst cooldown counters (`steps_since_burst`), and relative room thermal deviations (`T1_rel`..`T9_rel`) to eliminate winter-to-spring covariate drift.
    * **Selected Model:** Pruned **Extra Trees Regressor (Top 30 features, `n_estimators=350`, `max_depth=18`, `max_features=0.8`)**, achieving **Test RMSE = 57.68 Wh**, **Test MAE = 24.87 Wh**, and **Test $R^2 = 0.6003$**.

    ### 4. Operational Limitations & Ethical Considerations
    * **Unscheduled Stochastic Events:** Sudden manual activation of high-wattage appliances (ovens, dryers) without prior thermal or humidity buildup produces positive right-tail residuals.
    * **Single-Building Generalization:** Trained on one Belgian low-energy residence; deploying to homes with different occupancy sizes, HVAC systems, or climates requires local fine-tuning.
    * **Privacy:** Sub-metered lighting and room humidity reveal occupancy schedules; edge deployment on a local gateway is recommended over raw cloud streaming.
    """)