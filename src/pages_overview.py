"""Modules 1-4: Home Dashboard, Dataset Explorer, Data Preprocessing, and EDA."""

from __future__ import annotations

from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import gaussian_kde
import streamlit as st

from src.data_generator import TARGET_COLUMN
from src.prediction import format_inr_currency
from src.preprocessing import PreprocessingConfig
from src.ui_components import (
    PROPTECH_PALETTE,
    render_animated_kpi_row,
    render_pipeline_stepper,
    style_plotly_fig,
)


def render_home_dashboard() -> None:
    """Module 1: Executive PropTech Home Dashboard."""
    raw_df: pd.DataFrame = st.session_state["raw_df"]
    prep_bundle: Dict[str, Any] = st.session_state["prep_bundle"]
    cleaned_df: pd.DataFrame = prep_bundle["cleaned_df"]
    leaderboard: pd.DataFrame = st.session_state["leaderboard"]
    active_model: str = st.session_state["active_model"]

    best_row = leaderboard.iloc[0]
    best_r2 = float(best_row["R2"])
    mean_price_lakhs = float(cleaned_df[TARGET_COLUMN].mean())
    if mean_price_lakhs >= 100.0:
        mean_val = round(mean_price_lakhs / 100.0, 2)
        mean_suffix = " Cr"
    else:
        mean_val = round(mean_price_lakhs, 2)
        mean_suffix = " L"

    st.markdown(
        f"""
        <div class="hero-banner">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
            <span class="live-pill"><span class="pulse-dot"></span> LIVE MODEL READY • {active_model.upper()}</span>
            <span style="color:#A5B4FC; font-size:0.82rem; font-weight:600;">Executive PropTech & Fintech ML Workbench</span>
          </div>
          <div class="hero-title">Intelligent Real Estate Price Prediction & AI Valuation Suite</div>
          <p class="hero-sub">
            End-to-end automated valuation engine combining feature engineering, multi-model benchmarking, SHAP explainability, fairness auditing, and real-time portfolio analytics.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_pipeline_stepper("predict")

    render_animated_kpi_row(
        [
            {
                "label": "Total Records",
                "value": len(cleaned_df),
                "decimals": 0,
                "prefix": "",
                "suffix": "",
                "delta": f"{len(raw_df) - len(cleaned_df)} anomalies cleaned",
                "accent": "#4F46E5",
            },
            {
                "label": "Active Features",
                "value": len(prep_bundle["feature_columns"]),
                "decimals": 0,
                "prefix": "",
                "suffix": "",
                "delta": f"{len(prep_bundle['numeric_features'])} numeric • {len(prep_bundle['categorical_features'])} categorical",
                "accent": "#06B6D4",
            },
            {
                "label": "Best Model R²",
                "value": best_r2,
                "decimals": 4,
                "prefix": "",
                "suffix": "",
                "delta": f"Leader: {best_row['Model']}",
                "accent": "#10B981",
            },
            {
                "label": "Mean Property Price",
                "value": mean_val,
                "decimals": 2,
                "prefix": "₹",
                "suffix": mean_suffix,
                "delta": f"Median: {format_inr_currency(float(cleaned_df[TARGET_COLUMN].median()))}",
                "accent": "#F59E0B",
            },
        ]
    )

    c1, c2 = st.columns([1.45, 1])
    with c1:
        city_stats = (
            cleaned_df.groupby("City", as_index=False)
            .agg(
                Median_Price=(TARGET_COLUMN, "median"),
                Mean_Price=(TARGET_COLUMN, "mean"),
                Mean_Area=("Area_SqFt", "mean"),
                Listings=(TARGET_COLUMN, "count"),
            )
            .sort_values("Median_Price", ascending=False)
        )
        city_stats["Price_Per_SqFt"] = (
            (city_stats["Mean_Price"] * 100000.0) / city_stats["Mean_Area"].clip(lower=1)
        ).round(0)

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=city_stats["City"],
                y=city_stats["Median_Price"],
                name="Median Price (₹ Lakhs)",
                marker_color="#4F46E5",
                text=city_stats["Median_Price"].round(1),
                textposition="outside",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=city_stats["City"],
                y=city_stats["Mean_Price"],
                name="Mean Price (₹ Lakhs)",
                mode="lines+markers",
                line=dict(color="#10B981", width=3),
                marker=dict(size=9, color="#10B981"),
            )
        )
        style_plotly_fig(fig, "City-Wise Property Valuation Overview (₹ Lakhs)", height=410)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        ptype_counts = (
            cleaned_df.groupby("Property_Type", as_index=False)[TARGET_COLUMN]
            .agg(["count", "mean"])
            .reset_index()
        )
        fig_donut = px.pie(
            ptype_counts,
            names="Property_Type",
            values="count",
            hole=0.56,
            color_discrete_sequence=PROPTECH_PALETTE,
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+label")
        style_plotly_fig(fig_donut, "Portfolio Mix by Property Type", height=410)
        st.plotly_chart(fig_donut, use_container_width=True)

    # Executive Summary Insights Cards
    top_city = city_stats.iloc[0]
    corr_area = float(cleaned_df["Area_SqFt"].corr(cleaned_df[TARGET_COLUMN])) if "Area_SqFt" in cleaned_df else 0.0
    corr_metro = float(cleaned_df["Distance_Metro_km"].corr(cleaned_df[TARGET_COLUMN])) if "Distance_Metro_km" in cleaned_df else 0.0

    st.markdown("#### 📌 Executive Market & Model Insights")
    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        st.markdown(
            f"""
            <div class="glass-card">
              <span class="badge-indigo">MARKET LEADER</span>
              <h4 style="margin:8px 0 4px 0;">{top_city['City']} Commands Highest Median</h4>
              <p style="color:#475569; font-size:0.86rem; margin:0;">
                Median valuation stands at <strong>{format_inr_currency(top_city['Median_Price'])}</strong>
                (avg ₹{int(top_city['Price_Per_SqFt']):,}/sq.ft.) across {int(top_city['Listings'])} listings.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ic2:
        st.markdown(
            f"""
            <div class="glass-card">
              <span class="badge-emerald">PRIMARY VALUE DRIVER</span>
              <h4 style="margin:8px 0 4px 0;">Carpet Area & Metro Proximity</h4>
              <p style="color:#475569; font-size:0.86rem; margin:0;">
                Area exhibits a strong positive correlation (<strong>r = {corr_area:.2f}</strong>) with price, while Metro distance shows a transit discount (<strong>r = {corr_metro:.2f}</strong>).
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ic3:
        st.markdown(
            f"""
            <div class="glass-card">
              <span class="badge-indigo">MODEL BENCHMARK</span>
              <h4 style="margin:8px 0 4px 0;">{best_row['Model']} Leads Accuracy</h4>
              <p style="color:#475569; font-size:0.86rem; margin:0;">
                Achieves <strong>R² = {best_row['R2']:.4f}</strong> with RMSE of <strong>₹{best_row['RMSE']:.2f} L</strong> and MAE of <strong>₹{best_row['MAE']:.2f} L</strong> on holdout validation.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_dataset_explorer(retrain_fn: Callable[[bool], None]) -> None:
    """Module 2: Dataset Explorer with CSV upload, live filters, badges, and describe()."""
    st.markdown("### 🗂️ Dataset Explorer & Schema Inspector")
    render_pipeline_stepper("data")

    up_col, info_col = st.columns([1.4, 1])
    with up_col:
        uploaded = st.file_uploader(
            "Upload Custom Housing CSV (optional — realistic Indian housing dataset loaded by default)",
            type=["csv"],
        )
        if uploaded is not None:
            try:
                user_df = pd.read_csv(uploaded)
                if TARGET_COLUMN not in user_df.columns:
                    num_cols = [c for c in user_df.columns if pd.api.types.is_numeric_dtype(user_df[c])]
                    if num_cols:
                        user_df = user_df.rename(columns={num_cols[-1]: TARGET_COLUMN})
                st.session_state["raw_df"] = user_df
                retrain_fn(True)
                st.success(f"Loaded `{uploaded.name}` ({len(user_df):,} rows) and synced models!")
            except Exception as exc:
                st.error(f"Unable to parse uploaded CSV: {exc}")

    raw_df: pd.DataFrame = st.session_state["raw_df"]
    with info_col:
        mem_kb = raw_df.memory_usage(deep=True).sum() / 1024.0
        st.markdown(
            f"""
            <div class="glass-card" style="padding:14px 18px;">
              <div style="font-weight:700; color:#0F172A; margin-bottom:6px;">Dataset Health Snapshot</div>
              <span class="badge-indigo">{raw_df.shape[0]:,} Rows</span>
              <span class="badge-indigo">{raw_df.shape[1]} Columns</span>
              <span class="badge-emerald">{mem_kb:.1f} KB RAM</span>
              <div style="margin-top:8px; font-size:0.83rem; color:#475569;">
                Missing cells: <strong>{int(raw_df.isna().sum().sum())}</strong> &nbsp;|&nbsp;
                Duplicate rows: <strong>{int(raw_df.duplicated().sum())}</strong>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Interactive Filter Bar
    f1, f2, f3, f4 = st.columns([1.2, 1.2, 1, 1.4])
    cities = sorted(raw_df["City"].dropna().unique().tolist()) if "City" in raw_df.columns else []
    sel_cities = f1.multiselect("Filter by City", cities, default=cities[:4] if len(cities) > 4 else cities)

    search_txt = f2.text_input("Search Locality / Property ID", placeholder="e.g., Indiranagar or Bandra")

    bhk_opts = sorted(raw_df["BHK"].dropna().unique().tolist()) if "BHK" in raw_df.columns else []
    sel_bhk = f3.multiselect("BHK", bhk_opts, default=bhk_opts)

    p_min = float(raw_df[TARGET_COLUMN].min())
    p_max = float(raw_df[TARGET_COLUMN].max())
    price_range = f4.slider(
        "Price Range (₹ Lakhs)",
        min_value=float(np.floor(p_min)),
        max_value=float(np.ceil(p_max)),
        value=(float(np.floor(p_min)), float(np.ceil(p_max))),
    )

    filtered = raw_df.copy()
    if sel_cities and "City" in filtered.columns:
        filtered = filtered[filtered["City"].isin(sel_cities)]
    if sel_bhk and "BHK" in filtered.columns:
        filtered = filtered[filtered["BHK"].isin(sel_bhk)]
    filtered = filtered[
        (filtered[TARGET_COLUMN] >= price_range[0]) & (filtered[TARGET_COLUMN] <= price_range[1])
    ]
    if search_txt.strip():
        mask = filtered.astype(str).apply(
            lambda col: col.str.contains(search_txt.strip(), case=False, na=False)
        ).any(axis=1)
        filtered = filtered[mask]

    st.caption(f"Showing **{len(filtered):,}** of **{len(raw_df):,}** records")
    st.dataframe(filtered, use_container_width=True, height=340)

    t1, t2 = st.tabs(["📊 Statistical Summary (`df.describe()`)", "🏷️ Column Types & Null Badges"])
    with t1:
        st.dataframe(filtered.describe(include="all").T.round(2), use_container_width=True)
    with t2:
        schema_df = pd.DataFrame(
            {
                "Column": raw_df.columns,
                "Dtype": [str(t) for t in raw_df.dtypes],
                "Non_Null_Count": [int(raw_df[c].notna().sum()) for c in raw_df.columns],
                "Null_Count": [int(raw_df[c].isna().sum()) for c in raw_df.columns],
                "Null_Pct": [round(float(raw_df[c].isna().mean() * 100), 2) for c in raw_df.columns],
                "Unique_Values": [int(raw_df[c].nunique(dropna=True)) for c in raw_df.columns],
            }
        )
        st.dataframe(schema_df, use_container_width=True, hide_index=True)


def render_data_preprocessing(retrain_fn: Callable[[bool], None]) -> None:
    """Module 3: Interactive Data Preprocessing Pipeline Builder."""
    st.markdown("### 🧹 Interactive Data Preprocessing Pipeline")
    render_pipeline_stepper("prep")

    cfg: PreprocessingConfig = st.session_state["prep_config"]
    prep_bundle: Dict[str, Any] = st.session_state["prep_bundle"]
    raw_df: pd.DataFrame = st.session_state["raw_df"]

    with st.form("preprocessing_pipeline_form"):
        c1, c2, c3 = st.columns(3)
        impute = c1.selectbox(
            "Missing Value Imputation",
            ["Median", "Mean", "KNN"],
            index=["Median", "Mean", "KNN"].index(cfg.impute_strategy),
        )
        outlier = c2.selectbox(
            "Outlier Detection & Capping",
            ["IQR Capping", "Z-Score Capping", "None"],
            index=["IQR Capping", "Z-Score Capping", "None"].index(cfg.outlier_method),
        )
        out_thresh = c3.number_input(
            "Outlier Threshold (1.5 for IQR / 3.0 for Z-Score)",
            min_value=1.0,
            max_value=5.0,
            value=1.5 if outlier == "IQR Capping" else 3.0,
            step=0.25,
        )

        c4, c5, c6 = st.columns(3)
        encoding = c4.selectbox(
            "Categorical Encoding",
            ["One-Hot Encoding", "Target Encoding"],
            index=["One-Hot Encoding", "Target Encoding"].index(cfg.encoding_method),
        )
        scaling = c5.selectbox(
            "Feature Scaling",
            ["StandardScaler", "MinMaxScaler", "RobustScaler"],
            index=["StandardScaler", "MinMaxScaler", "RobustScaler"].index(cfg.scaling_method),
        )
        test_split = c6.slider(
            "Test Split Ratio",
            min_value=0.10,
            max_value=0.40,
            value=float(cfg.test_size),
            step=0.05,
        )

        rem_dups = st.checkbox("Remove Exact & Near-Exact Duplicate Rows", value=cfg.remove_duplicates)

        apply_btn = st.form_submit_button(
            "⚡ Apply Preprocessing & Retrain Models", type="primary", use_container_width=True
        )
        if apply_btn:
            new_cfg = PreprocessingConfig(
                impute_strategy=impute,
                remove_duplicates=rem_dups,
                outlier_method=outlier,
                outlier_threshold=float(out_thresh),
                encoding_method=encoding,
                scaling_method=scaling,
                test_size=float(test_split),
                random_state=42,
            )
            st.session_state["prep_config"] = new_cfg
            with st.status("Executing preprocessing pipeline & retraining models...", expanded=True) as status:
                st.write(f"• Imputation: **{impute}** | Duplicates Removed: **{rem_dups}**")
                st.write(f"• Outlier Method: **{outlier}** (threshold={out_thresh})")
                st.write(f"• Encoding: **{encoding}** | Scaling: **{scaling}** | Split: **{int((1-test_split)*100)}/{int(test_split*100)}**")
                retrain_fn(False)
                status.update(label="Preprocessing & Model Sync Complete!", state="complete", expanded=False)
            st.rerun()

    prep_bundle = st.session_state["prep_bundle"]
    render_animated_kpi_row(
        [
            {
                "label": "Missing Values Fixed",
                "value": prep_bundle["missing_before"] - prep_bundle["missing_after"],
                "decimals": 0,
                "prefix": "",
                "suffix": "",
                "delta": f"Before: {prep_bundle['missing_before']} → After: {prep_bundle['missing_after']}",
                "accent": "#10B981",
            },
            {
                "label": "Duplicates Removed",
                "value": prep_bundle["duplicates_removed"],
                "decimals": 0,
                "prefix": "",
                "suffix": "",
                "delta": f"Clean rows: {prep_bundle['cleaned_shape'][0]:,}",
                "accent": "#4F46E5",
            },
            {
                "label": "Outliers Capped",
                "value": prep_bundle["outliers_capped"],
                "decimals": 0,
                "prefix": "",
                "suffix": "",
                "delta": f"Method: {prep_bundle['config'].outlier_method}",
                "accent": "#F59E0B",
            },
            {
                "label": "Encoded Features",
                "value": len(prep_bundle["transformed_feature_names"]),
                "decimals": 0,
                "prefix": "",
                "suffix": "",
                "delta": f"Train: {len(prep_bundle['X_train'])} / Test: {len(prep_bundle['X_test'])}",
                "accent": "#06B6D4",
            },
        ]
    )

    # Visual Boxplot Shift (Before vs After Outlier Capping)
    inspect_col = st.selectbox(
        "Inspect Before vs. After Outlier Handling Distribution",
        [c for c in ["Price_Lakhs", "Area_SqFt", "Distance_Metro_km", "Property_Age_Years"] if c in raw_df.columns],
    )
    cleaned_df = prep_bundle["cleaned_df"]
    box_fig = go.Figure()
    box_fig.add_trace(
        go.Box(y=raw_df[inspect_col].dropna(), name="Before Preprocessing (Raw)", marker_color="#EF4444", boxmean=True)
    )
    box_fig.add_trace(
        go.Box(y=cleaned_df[inspect_col].dropna(), name="After Preprocessing (Cleaned)", marker_color="#10B981", boxmean=True)
    )
    style_plotly_fig(box_fig, f"Before vs. After Distribution Shift — {inspect_col}", height=390)
    st.plotly_chart(box_fig, use_container_width=True)


def render_eda_suite() -> None:
    """Module 4: Multi-tab Interactive Exploratory Data Analysis."""
    st.markdown("### 📈 Exploratory Data Analysis (EDA)")
    cleaned_df: pd.DataFrame = st.session_state["prep_bundle"]["cleaned_df"]

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Price Distribution & KDE",
            "🔥 Correlation Heatmap",
            "🔵 Feature vs. Price Trendlines",
            "🏙️ Neighborhood & Animated BHK View",
        ]
    )

    with tab1:
        c1, c2 = st.columns([3, 1])
        use_log = c2.checkbox("Apply Log10 Transform", value=False)
        nbins = c2.slider("Histogram Bins", 15, 70, 35)
        vals = cleaned_df[TARGET_COLUMN].dropna().to_numpy()
        plot_vals = np.log10(np.clip(vals, 1.0, None)) if use_log else vals
        xlabel = "Log10(Price in ₹ Lakhs)" if use_log else "Property Price (₹ Lakhs)"

        hist_fig = go.Figure()
        hist_fig.add_trace(
            go.Histogram(
                x=plot_vals,
                nbinsx=nbins,
                histnorm="probability density",
                name="Histogram Density",
                marker_color="rgba(79, 70, 229, 0.55)",
                marker_line=dict(color="#4F46E5", width=1),
            )
        )
        xs = np.linspace(plot_vals.min(), plot_vals.max(), 220)
        kde = gaussian_kde(plot_vals)
        hist_fig.add_trace(
            go.Scatter(
                x=xs,
                y=kde(xs),
                mode="lines",
                name="KDE Smooth Curve",
                line=dict(color="#10B981", width=3),
            )
        )
        style_plotly_fig(hist_fig, f"Distribution of {xlabel}", height=430)
        hist_fig.update_xaxes(title_text=xlabel)
        hist_fig.update_yaxes(title_text="Density")
        c1.plotly_chart(hist_fig, use_container_width=True)

    with tab2:
        num_cols = [c for c in cleaned_df.columns if pd.api.types.is_numeric_dtype(cleaned_df[c])]
        corr = cleaned_df[num_cols].corr().round(2)
        hm = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        style_plotly_fig(hm, "Interactive Feature Correlation Matrix", height=520)
        st.plotly_chart(hm, use_container_width=True)

    with tab3:
        x_feat = st.selectbox(
            "Select X-Axis Feature",
            [c for c in ["Area_SqFt", "Distance_Metro_km", "Property_Age_Years", "BHK", "Bathrooms"] if c in cleaned_df.columns],
        )
        color_by = st.selectbox("Color Points By", ["City", "Property_Type", "Furnishing_Status"])
        sample_df = cleaned_df.sample(min(900, len(cleaned_df)), random_state=42)
        scat = px.scatter(
            sample_df,
            x=x_feat,
            y=TARGET_COLUMN,
            color=color_by,
            color_discrete_sequence=PROPTECH_PALETTE,
            opacity=0.72,
            hover_data=["City", "Locality", "BHK", "Area_SqFt"],
        )
        # Compute OLS trendline directly with NumPy (no extra dependency required)
        xv = sample_df[x_feat].to_numpy(dtype=float)
        yv = sample_df[TARGET_COLUMN].to_numpy(dtype=float)
        valid = np.isfinite(xv) & np.isfinite(yv)
        if valid.sum() >= 2:
            slope, intercept = np.polyfit(xv[valid], yv[valid], 1)
            x_line = np.linspace(xv[valid].min(), xv[valid].max(), 60)
            scat.add_trace(
                go.Scatter(
                    x=x_line,
                    y=slope * x_line + intercept,
                    mode="lines",
                    name="OLS Trendline",
                    line=dict(color="#0F172A", width=3, dash="dash"),
                )
            )
        style_plotly_fig(scat, f"{x_feat} vs. Property Price (with OLS Trendline)", height=460)
        st.plotly_chart(scat, use_container_width=True)

    with tab4:
        plot_kind = st.radio("Distribution Style", ["Violin Plot", "Box Plot"], horizontal=True)
        if plot_kind == "Violin Plot":
            nb_fig = px.violin(
                cleaned_df,
                x="City",
                y=TARGET_COLUMN,
                color="City",
                box=True,
                points=False,
                color_discrete_sequence=PROPTECH_PALETTE,
            )
        else:
            nb_fig = px.box(
                cleaned_df,
                x="City",
                y=TARGET_COLUMN,
                color="City",
                color_discrete_sequence=PROPTECH_PALETTE,
            )
        style_plotly_fig(nb_fig, "City & Neighborhood Price Spread", height=420)
        st.plotly_chart(nb_fig, use_container_width=True)

        # Animated frame slider across BHK configurations
        anim_df = (
            cleaned_df.groupby(["BHK", "City"], as_index=False)
            .agg(Mean_Price=(TARGET_COLUMN, "mean"), Mean_Area=("Area_SqFt", "mean"), Count=(TARGET_COLUMN, "count"))
            .sort_values("BHK")
        )
        anim_fig = px.scatter(
            anim_df,
            x="Mean_Area",
            y="Mean_Price",
            size="Count",
            color="City",
            animation_frame="BHK",
            range_x=[400, max(3800, anim_df["Mean_Area"].max() * 1.15)],
            range_y=[20, max(500, anim_df["Mean_Price"].max() * 1.15)],
            color_discrete_sequence=PROPTECH_PALETTE,
        )
        style_plotly_fig(anim_fig, "Animated Market Trajectory Across BHK Segments", height=430)
        st.plotly_chart(anim_fig, use_container_width=True)
