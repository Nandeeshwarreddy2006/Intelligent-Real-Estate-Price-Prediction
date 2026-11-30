"""Modules 5-10: Price Prediction, Model Comparison, Evaluation, Clustering/PCA, Tuning, Ensembles."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_generator import CITY_PROFILES, DEFAULT_AMENITIES
from src.evaluation import compute_residual_diagnostics, run_kfold_cv
from src.prediction import (
    build_input_dataframe,
    format_inr_currency,
    predict_property_valuation,
)
from src.train_model import (
    run_clustering_and_pca,
    run_hyperparameter_tuning,
    train_all_benchmark_models,
    train_ensemble_suite,
)
from src.ui_components import (
    PROPTECH_PALETTE,
    render_animated_kpi_row,
    render_pipeline_stepper,
    style_plotly_fig,
)


def render_price_prediction() -> None:
    """Module 5: Real-Time Interactive Property Valuation Studio."""
    st.markdown("### 🏡 Live Property Price Prediction Studio")
    render_pipeline_stepper("predict")

    prep_bundle: Dict[str, Any] = st.session_state["prep_bundle"]
    cleaned_df: pd.DataFrame = prep_bundle["cleaned_df"]
    trained_models: Dict[str, Dict[str, Any]] = st.session_state["trained_models"]
    custom_features: Dict[str, Any] = st.session_state.get("custom_features", {})

    model_names = list(trained_models.keys())
    default_idx = (
        model_names.index(st.session_state["active_model"])
        if st.session_state["active_model"] in model_names
        else 0
    )

    left, right = st.columns([1.15, 1.35], gap="large")
    with left:
        st.markdown("#### 🛠️ Property Configurator")
        selected_model = st.selectbox(
            "Valuation Model Engine",
            model_names,
            index=default_idx,
            key="pred_model_select",
        )
        st.session_state["active_model"] = selected_model

        c1, c2 = st.columns(2)
        city_opts = sorted(cleaned_df["City"].dropna().unique().tolist()) if "City" in cleaned_df else list(CITY_PROFILES.keys())
        city = c1.selectbox("City", city_opts, key="pred_city")
        loc_opts = (
            sorted(cleaned_df[cleaned_df["City"] == city]["Locality"].dropna().unique().tolist())
            if "Locality" in cleaned_df.columns
            else CITY_PROFILES.get(city, {}).get("localities", ["Central"])
        )
        locality = c2.selectbox("Locality", loc_opts or ["Central"], key="pred_locality")

        property_type = st.radio(
            "Property Type",
            ["Apartment", "Independent House", "Villa", "Penthouse"],
            horizontal=True,
            key="pred_ptype",
        )
        furnishing = st.radio(
            "Furnishing Status",
            ["Unfurnished", "Semi-Furnished", "Fully Furnished"],
            index=1,
            horizontal=True,
            key="pred_furn",
        )

        area_sqft = st.slider("Carpet / Super Area (Sq. Ft.)", 450, 5500, 1450, step=50, key="pred_area")
        s1, s2, s3 = st.columns(3)
        bhk = s1.slider("BHK", 1, 5, 3, key="pred_bhk")
        bathrooms = s2.slider("Bathrooms", 1, 6, 3, key="pred_bath")
        parking = s3.slider("Parking Slots", 0, 3, 1, key="pred_park")

        s4, s5, s6 = st.columns(3)
        age = s4.slider("Age (Years)", 0.0, 30.0, 4.0, step=0.5, key="pred_age")
        metro = s5.slider("Metro Dist (km)", 0.2, 15.0, 1.8, step=0.2, key="pred_metro")
        floor = s6.slider("Floor No.", 0, 28, 7, key="pred_floor")

        st.markdown("**Amenities & Community Features**")
        active_amenities = [a for a in DEFAULT_AMENITIES if a in prep_bundle["feature_columns"]]
        amenity_inputs: Dict[str, Any] = {}
        if active_amenities:
            am_cols = st.columns(len(active_amenities))
            for idx, am in enumerate(active_amenities):
                amenity_inputs[am] = int(
                    am_cols[idx].toggle(am.replace("_", " "), value=(idx in (1, 2, 3)), key=f"pred_am_{am}")
                )

        # Render controls for custom features added in Module 16
        if custom_features:
            st.markdown("**Custom Engineered Features (from Studio)**")
            cf_cols = st.columns(min(3, len(custom_features)))
            for idx, (cf_name, cf_meta) in enumerate(custom_features.items()):
                if cf_name not in prep_bundle["feature_columns"]:
                    continue
                col_w = cf_cols[idx % len(cf_cols)]
                if cf_meta["kind"] == "Binary Amenity (0/1)":
                    amenity_inputs[cf_name] = int(
                        col_w.toggle(cf_name.replace("_", " "), value=True, key=f"pred_cf_{cf_name}")
                    )
                else:
                    amenity_inputs[cf_name] = float(
                        col_w.number_input(
                            cf_name.replace("_", " "),
                            value=float(cf_meta["default"]),
                            key=f"pred_cf_{cf_name}",
                        )
                    )

    input_payload = {
        "City": city,
        "Locality": locality,
        "Property_Type": property_type,
        "Area_SqFt": float(area_sqft),
        "BHK": int(bhk),
        "Bathrooms": int(bathrooms),
        "Property_Age_Years": float(age),
        "Distance_Metro_km": float(metro),
        "Floor_Number": int(floor),
        "Total_Floors": int(max(floor + 3, 12)),
        "Parking_Slots": int(parking),
        "Furnishing_Status": furnishing,
        **amenity_inputs,
    }

    input_df = build_input_dataframe(
        input_payload, prep_bundle["feature_columns"], cleaned_df
    )
    st.session_state["latest_input_df"] = input_df
    st.session_state["latest_input_summary"] = f"{bhk} BHK {property_type} • {area_sqft} sq.ft. • {locality}, {city}"

    model_bundle = trained_models[selected_model]
    valuation = predict_property_valuation(
        pipeline=model_bundle["pipeline"],
        input_df=input_df,
        reference_df=cleaned_df,
        model_rmse=model_bundle["metrics"]["RMSE"],
        city=city,
        area_sqft=area_sqft,
    )

    with right:
        pred_l = valuation["predicted_lakhs"]
        display_num = round(pred_l / 100.0, 2) if pred_l >= 100.0 else round(pred_l, 2)
        display_unit = " Cr" if pred_l >= 100.0 else " Lakhs"
        diff_sign = "+" if valuation["pct_vs_city"] >= 0 else ""

        render_animated_kpi_row(
            [
                {
                    "label": "Estimated Valuation",
                    "value": display_num,
                    "decimals": 2,
                    "prefix": "₹",
                    "suffix": display_unit,
                    "delta": f"90% Range: {format_inr_currency(valuation['ci_low_lakhs'])} – {format_inr_currency(valuation['ci_high_lakhs'])}",
                    "accent": "#4F46E5",
                },
                {
                    "label": "Rate per Sq. Ft.",
                    "value": valuation["price_per_sqft"],
                    "decimals": 0,
                    "prefix": "₹",
                    "suffix": "/sf",
                    "delta": f"{diff_sign}{valuation['pct_vs_city']}% vs {city} avg (₹{int(valuation['city_avg_ppsf']):,})",
                    "accent": "#10B981" if valuation["pct_vs_city"] <= 10 else "#F59E0B",
                },
            ],
            height=138,
        )

        # Confidence Interval Gauge
        gauge_max = max(300.0, valuation["ci_high_lakhs"] * 1.25)
        gauge_fig = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=valuation["predicted_lakhs"],
                number={"prefix": "₹", "suffix": " L", "font": {"size": 32, "color": "#0F172A"}},
                delta={"reference": valuation["city_avg_ppsf"] * area_sqft / 100000.0, "relative": False, "valueformat": ".1f"},
                title={"text": f"Valuation Confidence Gauge ({selected_model})", "font": {"size": 14}},
                gauge={
                    "axis": {"range": [0, gauge_max]},
                    "bar": {"color": "#4F46E5"},
                    "steps": [
                        {"range": [0, valuation["ci_low_lakhs"]], "color": "#E2E8F0"},
                        {"range": [valuation["ci_low_lakhs"], valuation["ci_high_lakhs"]], "color": "#C7D2FE"},
                        {"range": [valuation["ci_high_lakhs"], gauge_max], "color": "#F1F5F9"},
                    ],
                    "threshold": {
                        "line": {"color": "#10B981", "width": 4},
                        "thickness": 0.78,
                        "value": valuation["predicted_lakhs"],
                    },
                },
            )
        )
        style_plotly_fig(gauge_fig, height=255)
        st.plotly_chart(gauge_fig, use_container_width=True)

        # 5-Year Appreciation Projection
        proj_df = valuation["projection_df"]
        proj_fig = go.Figure()
        colors = ["#94A3B8", "#4F46E5", "#10B981"]
        for idx, col in enumerate(
            ["Conservative (5.5% CAGR)", "Expected (8.2% CAGR)", "Bullish (11.4% CAGR)"]
        ):
            proj_fig.add_trace(
                go.Scatter(
                    x=proj_df["Year"],
                    y=proj_df[col],
                    mode="lines+markers",
                    name=col,
                    line=dict(width=3 if idx == 1 else 2, color=colors[idx]),
                )
            )
        style_plotly_fig(proj_fig, "5-Year Capital Appreciation Forecast (₹ Lakhs)", height=280)
        st.plotly_chart(proj_fig, use_container_width=True)

        if st.button("💾 Save Valuation to Reports & History", type="primary", use_container_width=True):
            st.session_state["prediction_history"].insert(
                0,
                {
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "City": city,
                    "Locality": locality,
                    "Property_Type": property_type,
                    "BHK": bhk,
                    "Area_SqFt": area_sqft,
                    "Furnishing": furnishing,
                    "Model_Used": selected_model,
                    "Predicted_Lakhs": valuation["predicted_lakhs"],
                    "Formatted_Price": valuation["formatted_price"],
                    "Rate_SqFt": int(valuation["price_per_sqft"]),
                },
            )
            st.success("Saved valuation snapshot to Module 14 (Reports & History)!")


def render_model_comparison() -> None:
    """Module 6: Live ML Model Benchmark Runner & Leaderboard."""
    st.markdown("### 🏁 ML Model Comparison & Live Benchmark")
    render_pipeline_stepper("train")

    prep_bundle = st.session_state["prep_bundle"]
    all_algos = [
        "Linear Regression",
        "Ridge Regression",
        "Lasso Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "XGBoost",
    ]
    selected = st.multiselect(
        "Select Regression Algorithms to Benchmark",
        all_algos,
        default=all_algos,
    )

    if st.button("🚀 Run Live Model Benchmark", type="primary"):
        if not selected:
            st.warning("Select at least one model to benchmark.")
        else:
            pbar = st.progress(0.0, text="Initializing benchmark...")
            with st.status("Training & evaluating selected models...", expanded=True) as status:
                def _cb(idx: int, total: int, name: str) -> None:
                    pbar.progress(idx / total, text=f"Training {name} ({idx}/{total})...")
                    st.write(f"Fitting pipeline for **{name}**...")

                trained, lb = train_all_benchmark_models(prep_bundle, selected_models=selected, progress_cb=_cb)
                st.session_state["trained_models"] = trained
                st.session_state["leaderboard"] = lb
                st.session_state["active_model"] = str(lb.iloc[0]["Model"])
                status.update(label="Benchmark Complete — Leaderboard Updated!", state="complete", expanded=False)
            pbar.empty()

    lb: pd.DataFrame = st.session_state["leaderboard"]
    st.markdown("#### 🏆 Performance Leaderboard")
    st.dataframe(
        lb.style.highlight_max(subset=["R2", "Adjusted_R2"], color="#DCFCE7")
        .highlight_min(subset=["RMSE", "MAE", "Train_Time_ms"], color="#EEF2FF"),
        use_container_width=True,
        hide_index=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_r2 = px.bar(
            lb,
            x="Model",
            y=["R2", "Train_R2"],
            barmode="group",
            color_discrete_sequence=["#4F46E5", "#10B981"],
        )
        style_plotly_fig(fig_r2, "Test R² vs. Train R² (Generalization Check)", height=390)
        st.plotly_chart(fig_r2, use_container_width=True)

    with c2:
        fig_err = px.bar(
            lb,
            x="Model",
            y=["RMSE", "MAE"],
            barmode="group",
            color_discrete_sequence=["#F59E0B", "#06B6D4"],
        )
        style_plotly_fig(fig_err, "Error Metrics Comparison (₹ Lakhs — Lower is Better)", height=390)
        st.plotly_chart(fig_err, use_container_width=True)

    fig_time = px.bar(
        lb.sort_values("Train_Time_ms"),
        x="Train_Time_ms",
        y="Model",
        orientation="h",
        color="Train_Time_ms",
        color_continuous_scale="Viridis",
        text="Train_Time_ms",
    )
    style_plotly_fig(fig_time, "Model Training Latency (ms)", height=330)
    st.plotly_chart(fig_time, use_container_width=True)

    promote = st.selectbox(
        "Promote Active Production Model (used across Prediction, Evaluation & XAI)",
        lb["Model"].tolist(),
        index=lb["Model"].tolist().index(st.session_state["active_model"])
        if st.session_state["active_model"] in lb["Model"].tolist()
        else 0,
    )
    if st.button("✅ Set Active Production Model"):
        st.session_state["active_model"] = promote
        st.success(f"`{promote}` is now the active production model across the workbench.")


def render_model_evaluation() -> None:
    """Module 7: Deep-Dive Regression Diagnostics, Residuals, Q-Q & K-Fold CV."""
    st.markdown("### 🎯 Model Evaluation & Residual Diagnostics")
    trained_models = st.session_state["trained_models"]
    prep_bundle = st.session_state["prep_bundle"]

    c_sel, c_k = st.columns([2, 1])
    model_names = list(trained_models.keys())
    idx = model_names.index(st.session_state["active_model"]) if st.session_state["active_model"] in model_names else 0
    chosen = c_sel.selectbox("Inspect Model", model_names, index=idx)
    k_folds = c_k.slider("Cross-Validation Folds (K)", 3, 10, 5)

    bundle = trained_models[chosen]
    m = bundle["metrics"]
    render_animated_kpi_row(
        [
            {"label": "R² Score", "value": m["R2"], "decimals": 4, "prefix": "", "suffix": "", "delta": f"Adj R²: {m['Adjusted_R2']:.4f}", "accent": "#10B981"},
            {"label": "RMSE (₹ Lakhs)", "value": m["RMSE"], "decimals": 2, "prefix": "₹", "suffix": " L", "delta": f"MSE: {m['MSE']:.1f}", "accent": "#4F46E5"},
            {"label": "MAE (₹ Lakhs)", "value": m["MAE"], "decimals": 2, "prefix": "₹", "suffix": " L", "delta": f"MAPE: {m['MAPE_Pct']:.2f}%", "accent": "#06B6D4"},
            {"label": "Train Time", "value": bundle["train_time_ms"], "decimals": 1, "prefix": "", "suffix": " ms", "delta": f"Train R²: {bundle['train_r2']:.4f}", "accent": "#F59E0B"},
        ]
    )

    diag = compute_residual_diagnostics(prep_bundle["y_test"], bundle["y_pred"])
    g1, g2 = st.columns(2)
    with g1:
        avp = go.Figure()
        avp.add_trace(
            go.Scatter(
                x=diag["y_true"],
                y=diag["y_pred"],
                mode="markers",
                name="Test Properties",
                marker=dict(color="#4F46E5", opacity=0.65, size=7),
            )
        )
        lo = float(min(diag["y_true"].min(), diag["y_pred"].min()))
        hi = float(max(diag["y_true"].max(), diag["y_pred"].max()))
        avp.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                name="Ideal Fit (y = x)",
                line=dict(color="#10B981", width=3, dash="dash"),
            )
        )
        style_plotly_fig(avp, "Actual vs. Predicted Property Price (₹ Lakhs)", height=390)
        avp.update_xaxes(title_text="Actual Price (₹ Lakhs)")
        avp.update_yaxes(title_text="Predicted Price (₹ Lakhs)")
        st.plotly_chart(avp, use_container_width=True)

    with g2:
        res_hist = go.Figure()
        res_hist.add_trace(
            go.Histogram(
                x=diag["residuals"],
                nbinsx=35,
                marker_color="#06B6D4",
                opacity=0.8,
                name="Residuals",
            )
        )
        res_hist.add_vline(x=0, line_dash="dash", line_color="#EF4444", line_width=2)
        style_plotly_fig(res_hist, "Residual Error Distribution (Actual − Predicted)", height=390)
        res_hist.update_xaxes(title_text="Residual Error (₹ Lakhs)")
        st.plotly_chart(res_hist, use_container_width=True)

    g3, g4 = st.columns(2)
    with g3:
        qq = go.Figure()
        qq.add_trace(
            go.Scatter(
                x=diag["qq_theoretical"],
                y=diag["qq_sample"],
                mode="markers",
                name="Sample Quantiles",
                marker=dict(color="#4F46E5", size=6, opacity=0.7),
            )
        )
        qq.add_trace(
            go.Scatter(
                x=diag["qq_theoretical"],
                y=diag["qq_fit_y"],
                mode="lines",
                name="Normal Reference",
                line=dict(color="#EF4444", width=2),
            )
        )
        style_plotly_fig(qq, "Normal Q-Q Plot (Standardized Residuals)", height=380)
        qq.update_xaxes(title_text="Theoretical Quantiles")
        qq.update_yaxes(title_text="Sample Quantiles")
        st.plotly_chart(qq, use_container_width=True)

    with g4:
        with st.spinner(f"Running {k_folds}-Fold Cross-Validation..."):
            cv_res = run_kfold_cv(
                bundle["pipeline"],
                prep_bundle["X_train"],
                prep_bundle["y_train"],
                n_splits=k_folds,
            )
        cv_fig = go.Figure()
        cv_fig.add_trace(
            go.Box(
                y=cv_res["r2_scores"],
                boxpoints="all",
                jitter=0.35,
                pointpos=-1.5,
                name=f"{k_folds}-Fold R²",
                marker_color="#10B981",
            )
        )
        style_plotly_fig(
            cv_fig,
            f"{k_folds}-Fold CV R² Stability (Mean: {cv_res['mean_r2']:.4f} ± {cv_res['std_r2']:.4f})",
            height=380,
        )
        st.plotly_chart(cv_fig, use_container_width=True)


def render_clustering_pca() -> None:
    """Module 8: Unsupervised K-Means Segmentation & 2D/3D PCA Projection."""
    st.markdown("### 🔮 Market Segmentation (K-Means Clustering & PCA)")
    prep_bundle = st.session_state["prep_bundle"]

    k_clusters = st.slider("Select Number of Market Clusters (K)", 2, 7, 4)
    res = run_clustering_and_pca(
        prep_bundle["cleaned_df"], prep_bundle["numeric_features"], n_clusters=k_clusters
    )

    c1, c2 = st.columns(2)
    with c1:
        elbow = go.Figure()
        elbow.add_trace(
            go.Scatter(
                x=res["k_range"],
                y=res["inertias"],
                mode="lines+markers",
                name="WCSS Inertia",
                line=dict(color="#4F46E5", width=3),
                marker=dict(size=9),
            )
        )
        style_plotly_fig(elbow, "Elbow Method (Optimal K Selection)", height=350)
        elbow.update_xaxes(title_text="Number of Clusters (K)")
        elbow.update_yaxes(title_text="Inertia")
        st.plotly_chart(elbow, use_container_width=True)

    with c2:
        sil = go.Figure()
        sil.add_trace(
            go.Bar(
                x=res["k_range"],
                y=res["silhouettes"],
                marker_color=["#10B981" if k == k_clusters else "#94A3B8" for k in res["k_range"]],
                text=res["silhouettes"],
                textposition="outside",
            )
        )
        style_plotly_fig(
            sil,
            f"Silhouette Score by K (Selected K={k_clusters}: {res['chosen_silhouette']:.4f})",
            height=350,
        )
        st.plotly_chart(sil, use_container_width=True)

    cdf = res["clustered_df"]
    ev = res["explained_variance"]
    p1, p2 = st.columns(2)
    with p1:
        fig2d = px.scatter(
            cdf,
            x="PC1",
            y="PC2",
            color="Market_Segment",
            hover_data=["City", "Area_SqFt", "BHK", "Price_Lakhs"],
            color_discrete_sequence=PROPTECH_PALETTE,
            opacity=0.78,
        )
        style_plotly_fig(fig2d, f"2D PCA Projection (PC1 {ev[0]:.1f}% • PC2 {ev[1]:.1f}% var)", height=430)
        st.plotly_chart(fig2d, use_container_width=True)

    with p2:
        fig3d = px.scatter_3d(
            cdf.sample(min(800, len(cdf)), random_state=42),
            x="PC1",
            y="PC2",
            z="PC3",
            color="Market_Segment",
            hover_data=["City", "Area_SqFt", "Price_Lakhs"],
            color_discrete_sequence=PROPTECH_PALETTE,
            opacity=0.8,
        )
        style_plotly_fig(fig3d, "3D Interactive PCA Market Tiers", height=430)
        st.plotly_chart(fig3d, use_container_width=True)

    st.markdown("#### 📋 Cluster Segment Profiles")
    st.dataframe(res["segment_summary"], use_container_width=True, hide_index=True)


def render_hyperparameter_tuning() -> None:
    """Module 9: Interactive Hyperparameter Tuning Studio (GridSearchCV / RandomizedSearchCV)."""
    st.markdown("### ⚙️ Hyperparameter Tuning Studio")
    render_pipeline_stepper("tune")
    prep_bundle = st.session_state["prep_bundle"]

    c1, c2, c3 = st.columns(3)
    model_choice = c1.selectbox(
        "Target Algorithm",
        ["Random Forest", "XGBoost", "Gradient Boosting", "Decision Tree", "Ridge Regression"],
    )
    search_method = c2.selectbox("Search Strategy", ["GridSearchCV", "RandomizedSearchCV"])
    cv_folds = c3.slider("CV Folds", 2, 5, 3)

    param_grid: Dict[str, Any] = {}
    if model_choice == "Random Forest":
        g1, g2, g3 = st.columns(3)
        param_grid["n_estimators"] = g1.multiselect("n_estimators", [80, 120, 180, 240], default=[80, 160 if 160 in [80,120,180,240] else 180])
        param_grid["max_depth"] = g2.multiselect("max_depth", [8, 12, 16, None], default=[12, 16])
        param_grid["min_samples_leaf"] = g3.multiselect("min_samples_leaf", [1, 2, 4], default=[1, 2])
    elif model_choice == "XGBoost":
        g1, g2, g3 = st.columns(3)
        param_grid["n_estimators"] = g1.multiselect("n_estimators", [100, 180, 250], default=[100, 180])
        param_grid["max_depth"] = g2.multiselect("max_depth", [3, 5, 7], default=[3, 5])
        param_grid["learning_rate"] = g3.multiselect("learning_rate", [0.03, 0.07, 0.12], default=[0.07, 0.12])
    elif model_choice == "Gradient Boosting":
        g1, g2, g3 = st.columns(3)
        param_grid["n_estimators"] = g1.multiselect("n_estimators", [100, 160, 220], default=[100, 160])
        param_grid["max_depth"] = g2.multiselect("max_depth", [3, 4, 5], default=[3, 4])
        param_grid["learning_rate"] = g3.multiselect("learning_rate", [0.05, 0.08, 0.12], default=[0.05, 0.08])
    elif model_choice == "Decision Tree":
        g1, g2 = st.columns(2)
        param_grid["max_depth"] = g1.multiselect("max_depth", [6, 10, 14, 20], default=[6, 10, 14])
        param_grid["min_samples_leaf"] = g2.multiselect("min_samples_leaf", [1, 3, 5, 8], default=[2 if 2 in [1,3,5,8] else 3, 5])
    else:
        param_grid["alpha"] = st.multiselect("alpha", [0.1, 1.0, 5.0, 15.0, 40.0], default=[1.0, 5.0, 15.0])

    if st.button("🎛️ Launch Hyperparameter Optimization", type="primary"):
        if any(len(v) == 0 for v in param_grid.values()):
            st.warning("Ensure each hyperparameter has at least one selected value.")
        else:
            pbar = st.progress(0.15, text=f"Running {search_method} for {model_choice}...")
            with st.status(f"Executing {search_method} ({cv_folds}-fold CV)...", expanded=True) as status:
                res = run_hyperparameter_tuning(
                    prep_bundle=prep_bundle,
                    model_name=model_choice,
                    search_method=search_method,
                    param_grid=param_grid,
                    cv_folds=cv_folds,
                    n_iter=6,
                )
                pbar.progress(1.0, text="Optimization finished!")
                st.session_state["last_tuning_result"] = res
                status.update(
                    label=f"Tuning Complete in {res['elapsed_ms']} ms • Best CV R² = {res['best_cv_r2']:.4f}",
                    state="complete",
                    expanded=False,
                )
            pbar.empty()

    if "last_tuning_result" in st.session_state:
        res = st.session_state["last_tuning_result"]
        base_m = res["baseline_metrics"]
        tuned_m = res["tuned_metrics"]
        r2_lift = round(tuned_m["R2"] - base_m["R2"], 4)
        rmse_drop = round(base_m["RMSE"] - tuned_m["RMSE"], 2)

        render_animated_kpi_row(
            [
                {"label": "Baseline Test R²", "value": base_m["R2"], "decimals": 4, "prefix": "", "suffix": "", "delta": f"RMSE: ₹{base_m['RMSE']:.2f} L", "accent": "#64748B"},
                {"label": "Tuned Test R²", "value": tuned_m["R2"], "decimals": 4, "prefix": "", "suffix": "", "delta": f"Lift: {'+' if r2_lift >= 0 else ''}{r2_lift:.4f}", "accent": "#10B981"},
                {"label": "Tuned RMSE", "value": tuned_m["RMSE"], "decimals": 2, "prefix": "₹", "suffix": " L", "delta": f"Error reduced by ₹{rmse_drop:.2f} L", "accent": "#4F46E5"},
                {"label": "Search Time", "value": res["elapsed_ms"], "decimals": 0, "prefix": "", "suffix": " ms", "delta": res["search_method"], "accent": "#F59E0B"},
            ]
        )

        st.success(f"**Optimal Parameters Found:** `{res['best_params']}`")
        if st.button("🚀 Promote Tuned Model to Production State", type="primary"):
            tuned_name = f"{res['model_name']} (Tuned)"
            st.session_state["trained_models"][tuned_name] = {
                "name": tuned_name,
                "pipeline": res["tuned_pipeline"],
                "metrics": tuned_m,
                "train_r2": res["best_cv_r2"],
                "train_time_ms": res["elapsed_ms"],
                "y_pred": res["tuned_pipeline"].predict(prep_bundle["X_test"]),
            }
            st.session_state["active_model"] = tuned_name
            st.success(f"Promoted `{tuned_name}` as the live active model across Prediction, Evaluation & XAI!")

        cols_show = [c for c in res["cv_results_df"].columns if c.startswith("param_") or c in ("mean_test_score", "std_test_score", "rank_test_score")]
        st.dataframe(res["cv_results_df"][cols_show], use_container_width=True, hide_index=True)


def render_ensemble_learning() -> None:
    """Module 10: Bagging, Boosting, Random Forest, Voting & Stacking Ensembles."""
    st.markdown("### 🧩 Ensemble Learning Architecture & Benchmark")
    prep_bundle = st.session_state["prep_bundle"]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="glass-card">
              <span class="badge-indigo">VARIANCE REDUCTION</span>
              <h4 style="margin:8px 0 4px 0;">Bagging & Random Forest</h4>
              <p style="font-size:0.84rem; color:#475569; margin:0;">Trains parallel trees on bootstrap samples and averages predictions to stabilize high-variance decision trees.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="glass-card">
              <span class="badge-emerald">BIAS REDUCTION</span>
              <h4 style="margin:8px 0 4px 0;">AdaBoost & Gradient Boosting</h4>
              <p style="font-size:0.84rem; color:#475569; margin:0;">Sequentially corrects residual errors of prior weak learners using gradient descent in function space.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="glass-card">
              <span class="badge-indigo">META-LEARNING</span>
              <h4 style="margin:8px 0 4px 0;">Voting & Stacking Regressors</h4>
              <p style="font-size:0.84rem; color:#475569; margin:0;">Blends diverse model families (RF + GB + XGBoost/Ridge) via averaging or a meta-learner for peak accuracy.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    n_est = st.slider("Ensemble Base Estimators", 40, 200, 100, step=20)
    if st.button("⚡ Train & Compare Ensemble Suite", type="primary") or "ensemble_df" not in st.session_state:
        with st.status("Training Bagging, Boosting, Voting, and Stacking ensembles...", expanded=False):
            ens_res, ens_df = train_ensemble_suite(prep_bundle, n_estimators=n_est)
            st.session_state["ensemble_results"] = ens_res
            st.session_state["ensemble_df"] = ens_df

    ens_df: pd.DataFrame = st.session_state["ensemble_df"]
    st.dataframe(ens_df, use_container_width=True, hide_index=True)

    fig = px.bar(
        ens_df,
        x="Ensemble_Method",
        y="R2",
        color="RMSE",
        text="R2",
        color_continuous_scale="Tealgrn",
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    style_plotly_fig(fig, "Ensemble R² Lift Over Single Decision Tree Baseline", height=420)
    st.plotly_chart(fig, use_container_width=True)
