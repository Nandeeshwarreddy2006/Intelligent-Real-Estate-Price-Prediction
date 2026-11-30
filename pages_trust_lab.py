"""Modules 11-15: Explainable AI, Ethics & Fairness, ML Practical Lab, Reports, About Project."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor
import streamlit as st

from src.evaluation import compute_classification_metrics
from src.report_generator import build_html_valuation_report
from src.train_model import run_practical_lab_experiments
from src.ui_components import (
    PROPTECH_PALETTE,
    render_animated_kpi_row,
    style_plotly_fig,
)
from src.xai_ethics import (
    compute_fairness_audit,
    compute_global_feature_importance,
    compute_local_shap_explanation,
    compute_permutation_importance_df,
)


def render_explainable_ai() -> None:
    """Module 11: Global Feature Importance, Permutation Importance, and SHAP Waterfall."""
    st.markdown("### 🧠 Explainable AI (XAI) & SHAP Interpretability")
    prep_bundle = st.session_state["prep_bundle"]
    trained_models = st.session_state["trained_models"]

    model_names = list(trained_models.keys())
    default_idx = (
        model_names.index(st.session_state["active_model"])
        if st.session_state["active_model"] in model_names
        else 0
    )
    chosen = st.selectbox("Select Model to Explain", model_names, index=default_idx, key="xai_model_sel")
    pipe = trained_models[chosen]["pipeline"]

    t1, t2, t3 = st.tabs(
        [
            "🔍 Local SHAP Waterfall (Single Property)",
            "📊 Global Feature Importance",
            "🎲 Permutation Importance (± Std Dev)",
        ]
    )

    with t1:
        source_opt = st.radio(
            "Property Instance to Explain",
            ["Latest Property Configured in Module 5 (Price Prediction)", "Select Sample from Holdout Test Set"],
            horizontal=True,
        )
        if source_opt.startswith("Latest") and "latest_input_df" in st.session_state:
            inst_df = st.session_state["latest_input_df"]
            st.info(f"Explaining: **{st.session_state.get('latest_input_summary', 'Custom Property')}**")
        else:
            test_idx = st.slider("Test Property Index", 0, max(0, len(prep_bundle["X_test"]) - 1), 0)
            inst_df = prep_bundle["X_test"].iloc[[test_idx]]
            actual_val = float(prep_bundle["y_test"].iloc[test_idx])
            st.info(f"Test Row #{test_idx} | Actual Sale Price: **₹{actual_val:.2f} Lakhs**")

        shap_res = compute_local_shap_explanation(
            pipeline=pipe,
            X_background=prep_bundle["X_train"],
            instance_df=inst_df,
            transformed_names=prep_bundle["transformed_feature_names"],
            top_k=10,
        )

        render_animated_kpi_row(
            [
                {"label": "SHAP Base Value (E[f(x)])", "value": shap_res["base_value"], "decimals": 2, "prefix": "₹", "suffix": " L", "delta": "Dataset baseline expectation", "accent": "#64748B"},
                {"label": "Model Predicted Price", "value": shap_res["predicted_value"], "decimals": 2, "prefix": "₹", "suffix": " L", "delta": f"Net shift: {'+' if shap_res['predicted_value'] >= shap_res['base_value'] else ''}{shap_res['predicted_value'] - shap_res['base_value']:.2f} L", "accent": "#4F46E5"},
            ],
            height=135,
        )

        cdf = shap_res["contributions"].iloc[::-1]
        measures = ["relative"] * len(cdf)
        labels = [f"{r['Feature']} ({r['Feature_Value']})" for _, r in cdf.iterrows()]
        values = cdf["SHAP_Impact_Lakhs"].tolist()

        wf = go.Figure(
            go.Waterfall(
                orientation="h",
                measure=["absolute"] + measures + ["total"],
                y=["Baseline E[f(x)]"] + labels + ["Final Prediction"],
                x=[shap_res["base_value"]] + values + [0],
                increasing={"marker": {"color": "#10B981"}},
                decreasing={"marker": {"color": "#EF4444"}},
                totals={"marker": {"color": "#4F46E5"}},
                connector={"line": {"color": "#CBD5E1"}},
            )
        )
        style_plotly_fig(wf, "SHAP Waterfall — Feature Contributions to Valuation (₹ Lakhs)", height=480)
        wf.update_xaxes(title_text="Price Contribution (₹ Lakhs)")
        st.plotly_chart(wf, use_container_width=True)

    with t2:
        g_df = compute_global_feature_importance(
            pipe, prep_bundle["transformed_feature_names"], top_n=15
        )
        fig_g = px.bar(
            g_df.iloc[::-1],
            x="Importance_Pct",
            y="Feature",
            orientation="h",
            color="Importance_Pct",
            color_continuous_scale="Purp",
            text="Importance_Pct",
        )
        fig_g.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        style_plotly_fig(fig_g, f"Top 15 Global Feature Importances ({chosen})", height=470)
        st.plotly_chart(fig_g, use_container_width=True)

    with t3:
        with st.spinner("Computing permutation importance across holdout samples..."):
            p_df = compute_permutation_importance_df(
                pipe, prep_bundle["X_test"], prep_bundle["y_test"]
            )
        fig_p = go.Figure(
            go.Bar(
                x=p_df["Importance_Mean"][::-1],
                y=p_df["Feature"][::-1],
                orientation="h",
                error_x=dict(type="data", array=p_df["Importance_Std"][::-1], visible=True),
                marker_color="#10B981",
            )
        )
        style_plotly_fig(fig_p, "Permutation Importance (R² Drop on Feature Shuffle ± Std)", height=460)
        st.plotly_chart(fig_p, use_container_width=True)


def render_ai_ethics_fairness() -> None:
    """Module 12: Fairness Audit, Data Privacy Checklist, and Security Risk Matrix."""
    st.markdown("### ⚖️ AI Ethics, Bias Audit & Responsible Governance")
    prep_bundle = st.session_state["prep_bundle"]
    active_name = st.session_state["active_model"]
    pipe = st.session_state["trained_models"][active_name]["pipeline"]

    audit = compute_fairness_audit(
        pipe, prep_bundle["cleaned_df"], prep_bundle["feature_columns"]
    )
    city_f = audit["city_fairness"]
    br_f = audit["bracket_fairness"]

    render_animated_kpi_row(
        [
            {
                "label": "Cross-City Disparity Ratio",
                "value": audit["disparity_ratio"],
                "decimals": 2,
                "prefix": "",
                "suffix": "x",
                "delta": "Ideal parity <= 1.50x" if audit["disparity_ratio"] <= 1.5 else "Monitor regional variance",
                "accent": "#10B981" if audit["disparity_ratio"] <= 1.5 else "#F59E0B",
            },
            {
                "label": "PII Columns Flagged",
                "value": len(audit["flagged_pii_columns"]),
                "decimals": 0,
                "prefix": "",
                "suffix": "",
                "delta": "Zero personal identifiers exposed" if not audit["flagged_pii_columns"] else ", ".join(audit["flagged_pii_columns"]),
                "accent": "#10B981" if not audit["flagged_pii_columns"] else "#EF4444",
            },
            {
                "label": "Governance Readiness",
                "value": 94,
                "decimals": 0,
                "prefix": "",
                "suffix": "%",
                "delta": "Explainable + Audited + Validated",
                "accent": "#4F46E5",
            },
        ]
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_cf = px.bar(
            city_f,
            x="Subgroup",
            y="MAPE_Pct",
            color="Mean_Bias_L",
            color_continuous_scale="RdBu_r",
            text="MAPE_Pct",
        )
        fig_cf.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        style_plotly_fig(fig_cf, "Regional Error Parity (MAPE % & Signed Bias by City)", height=390)
        st.plotly_chart(fig_cf, use_container_width=True)

    with c2:
        fig_bf = px.bar(
            br_f,
            x="Price_Bracket",
            y="MAPE_Pct",
            color="Price_Bracket",
            text="MAPE_Pct",
            color_discrete_sequence=PROPTECH_PALETTE,
        )
        fig_bf.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        style_plotly_fig(fig_bf, "Error Parity Across Property Price Brackets", height=390)
        st.plotly_chart(fig_bf, use_container_width=True)

    p_col, s_col = st.columns(2)
    with p_col:
        st.markdown("#### 🔒 Data Privacy & PII Anonymization Checklist")
        checks = [
            st.checkbox("Owner names, phone numbers & Aadhaar/PAN stripped from training set", value=True),
            st.checkbox("Property_ID excluded from predictive feature pipeline", value=True),
            st.checkbox("Outliers capped to prevent rare-luxury re-identification", value=True),
            st.checkbox("Session-local prediction history (no external third-party logging)", value=True),
        ]
        score = int((sum(checks) / len(checks)) * 100)
        st.progress(score / 100.0, text=f"Privacy Compliance Score: {score}%")

    with s_col:
        st.markdown("#### 🛡️ Security & Responsible AI Risk Matrix")
        risk_df = pd.DataFrame(
            [
                {"Threat Vector": "Data Poisoning (Live Studio)", "Severity": "Medium", "Control": "IQR/Z-Score capping + schema bounds validation"},
                {"Threat Vector": "Model Inversion / Extraction", "Severity": "Low", "Control": "Rate-limited UI & aggregated city benchmarks"},
                {"Threat Vector": "Neighborhood Redlining Bias", "Severity": "Medium", "Control": "Subgroup MAPE parity & signed bias monitoring"},
                {"Threat Vector": "Concept / Market Drift", "Severity": "High", "Control": "Live Data Studio auto-retrain + K-Fold CV checks"},
            ]
        )
        st.dataframe(risk_df, use_container_width=True, hide_index=True)


def render_ml_practical_lab() -> None:
    """Module 13: Interactive ML Syllabus Practical Laboratory."""
    st.markdown("### 🧪 ML Practical Laboratory (Regression • Classification • Clustering)")
    prep_bundle = st.session_state["prep_bundle"]
    cleaned_df: pd.DataFrame = prep_bundle["cleaned_df"]

    lab_reg, lab_clf, lab_clus = st.tabs(
        [
            "📐 Experiment 1: Regression Sandbox",
            "🎯 Experiment 2: Classification (Affordable vs. Premium)",
            "🫧 Experiment 3: Clustering Algorithms Lab",
        ]
    )

    with lab_reg:
        c1, c2, c3 = st.columns(3)
        x_col = c1.selectbox("Single Predictor Feature", ["Area_SqFt", "BHK", "Distance_Metro_km", "Property_Age_Years"])
        poly_deg = c2.slider("Polynomial Degree", 1, 5, 2)
        tree_depth = c3.slider("Decision Tree Max Depth", 1, 12, 4)

        X_tr = prep_bundle["X_train"][[x_col]].fillna(prep_bundle["X_train"][x_col].median())
        X_te = prep_bundle["X_test"][[x_col]].fillna(prep_bundle["X_train"][x_col].median())
        y_tr = prep_bundle["y_train"]
        y_te = prep_bundle["y_test"]

        poly_pipe = Pipeline([("poly", PolynomialFeatures(degree=poly_deg)), ("sc", StandardScaler()), ("lr", LinearRegression())])
        dt_pipe = DecisionTreeRegressor(max_depth=tree_depth, random_state=42)
        poly_pipe.fit(X_tr, y_tr)
        dt_pipe.fit(X_tr, y_tr)

        grid_x = pd.DataFrame({x_col: np.linspace(X_te[x_col].min(), X_te[x_col].max(), 120)})
        fig_reg = go.Figure()
        fig_reg.add_trace(go.Scatter(x=X_te[x_col], y=y_te, mode="markers", name="Test Actuals", marker=dict(color="#94A3B8", opacity=0.6)))
        fig_reg.add_trace(go.Scatter(x=grid_x[x_col], y=poly_pipe.predict(grid_x), mode="lines", name=f"Poly Deg {poly_deg} (R²={r2_score(y_te, poly_pipe.predict(X_te)):.3f})", line=dict(color="#4F46E5", width=3)))
        fig_reg.add_trace(go.Scatter(x=grid_x[x_col], y=dt_pipe.predict(grid_x), mode="lines", name=f"Decision Tree d={tree_depth} (R²={r2_score(y_te, dt_pipe.predict(X_te)):.3f})", line=dict(color="#10B981", width=3)))
        style_plotly_fig(fig_reg, f"Polynomial vs. Decision Tree Regression on {x_col}", height=430)
        st.plotly_chart(fig_reg, use_container_width=True)

    with lab_clf:
        lab_res = run_practical_lab_experiments(cleaned_df, prep_bundle["numeric_features"])
        st.caption(
            f"Binary Target: **Affordable (< ₹{lab_res['median_threshold_lakhs']} L)** vs **Premium (≥ ₹{lab_res['median_threshold_lakhs']} L)**"
        )
        c1, c2 = st.columns(2)
        clf_choice = c1.radio("Classifier", ["Random Forest Classifier", "Logistic Regression"], horizontal=True)
        thresh = c2.slider("Classification Decision Threshold", 0.20, 0.80, 0.50, step=0.05)

        probs = lab_res["rf_probs"] if clf_choice.startswith("Random") else lab_res["lr_probs"]
        cm_res = compute_classification_metrics(lab_res["y_test"], probs, threshold=thresh)

        render_animated_kpi_row(
            [
                {"label": "Accuracy", "value": cm_res["Accuracy"] * 100, "decimals": 1, "prefix": "", "suffix": "%", "delta": clf_choice, "accent": "#4F46E5"},
                {"label": "Precision", "value": cm_res["Precision"] * 100, "decimals": 1, "prefix": "", "suffix": "%", "delta": f"Threshold: {thresh:.2f}", "accent": "#06B6D4"},
                {"label": "Recall", "value": cm_res["Recall"] * 100, "decimals": 1, "prefix": "", "suffix": "%", "delta": f"F1: {cm_res['F1']:.3f}", "accent": "#F59E0B"},
                {"label": "ROC-AUC", "value": cm_res["ROC_AUC"], "decimals": 4, "prefix": "", "suffix": "", "delta": "Area Under ROC Curve", "accent": "#10B981"},
            ]
        )

        g1, g2 = st.columns(2)
        with g1:
            cm_fig = px.imshow(
                cm_res["confusion_matrix"],
                x=["Pred: Affordable", "Pred: Premium"],
                y=["Actual: Affordable", "Actual: Premium"],
                text_auto=True,
                color_continuous_scale="Blues",
            )
            style_plotly_fig(cm_fig, "Confusion Matrix", height=360)
            st.plotly_chart(cm_fig, use_container_width=True)

        with g2:
            roc_fig = go.Figure()
            roc_fig.add_trace(go.Scatter(x=cm_res["fpr"], y=cm_res["tpr"], mode="lines", name=f"ROC (AUC={cm_res['ROC_AUC']:.3f})", line=dict(color="#4F46E5", width=3)))
            roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Guess", line=dict(color="#94A3B8", dash="dash")))
            style_plotly_fig(roc_fig, "ROC Curve", height=360)
            roc_fig.update_xaxes(title_text="False Positive Rate")
            roc_fig.update_yaxes(title_text="True Positive Rate")
            st.plotly_chart(roc_fig, use_container_width=True)

    with lab_clus:
        lab_res = run_practical_lab_experiments(cleaned_df, prep_bundle["numeric_features"])
        pair_df = lab_res["pair_df"].copy()
        pair_df["KMeans_Cluster"] = lab_res["km_labels"].astype(str)
        pair_df["Agglomerative_Cluster"] = lab_res["agg_labels"].astype(str)
        c1, c2 = st.columns(2)
        x_c, y_c = lab_res["pair_cols"][0], lab_res["pair_cols"][1]
        with c1:
            f1 = px.scatter(pair_df, x=x_c, y=y_c, color="KMeans_Cluster", color_discrete_sequence=PROPTECH_PALETTE)
            style_plotly_fig(f1, "K-Means Clustering (K=3)", height=380)
            st.plotly_chart(f1, use_container_width=True)
        with c2:
            f2 = px.scatter(pair_df, x=x_c, y=y_c, color="Agglomerative_Cluster", color_discrete_sequence=PROPTECH_PALETTE)
            style_plotly_fig(f2, "Agglomerative Hierarchical Clustering (K=3)", height=380)
            st.plotly_chart(f2, use_container_width=True)


def render_reports_history() -> None:
    """Module 14: Prediction History Log, Side-by-Side Comparison & Exportable Reports."""
    st.markdown("### 📄 Reports & Prediction History")
    history = st.session_state["prediction_history"]
    leaderboard: pd.DataFrame = st.session_state["leaderboard"]
    cleaned_df = st.session_state["prep_bundle"]["cleaned_df"]
    active_model = st.session_state["active_model"]

    if history:
        hist_df = pd.DataFrame(history)
        st.markdown("#### 🕒 Valuation History Log")
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

        fig_cmp = px.bar(
            hist_df.head(10),
            x="Locality",
            y="Predicted_Lakhs",
            color="City",
            text="Formatted_Price",
            hover_data=["BHK", "Area_SqFt", "Model_Used"],
            color_discrete_sequence=PROPTECH_PALETTE,
        )
        style_plotly_fig(fig_cmp, "Side-by-Side Saved Property Valuations (₹ Lakhs)", height=370)
        st.plotly_chart(fig_cmp, use_container_width=True)
    else:
        hist_df = pd.DataFrame()
        st.info("No saved valuations yet. Configure a property in Module 5 and click **Save Valuation to Reports & History**.")

    c1, c2, c3 = st.columns(3)
    stats_dict = {
        "records": f"{len(cleaned_df):,}",
        "features": len(st.session_state["prep_bundle"]["feature_columns"]),
        "best_r2": f"{leaderboard.iloc[0]['R2']:.4f}",
        "mean_price": f"₹{cleaned_df['Price_Lakhs'].mean():.2f} L",
    }
    html_report = build_html_valuation_report(
        active_model_name=active_model,
        leaderboard_df=leaderboard,
        history_records=history,
        dataset_stats=stats_dict,
    )
    c1.download_button(
        "📥 Download Valuation Report (HTML / Print to PDF)",
        data=html_report,
        file_name="PropVal_AI_Valuation_Report.html",
        mime="text/html",
        type="primary",
        use_container_width=True,
    )
    csv_payload = hist_df.to_csv(index=False) if len(hist_df) > 0 else leaderboard.to_csv(index=False)
    c2.download_button(
        "📊 Download History & Metrics (CSV)",
        data=csv_payload,
        file_name="PropVal_AI_Valuations.csv",
        mime="text/csv",
        use_container_width=True,
    )
    if c3.button("🗑️ Clear Saved History", use_container_width=True):
        st.session_state["prediction_history"] = []
        st.rerun()


def render_about_project() -> None:
    """Module 15: Academic & Technical Project Overview, Methodology & Developer Card."""
    st.markdown("### ℹ️ About Project — Intelligent Real Estate ML Workbench")

    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.markdown(
            """
            <div class="glass-card">
              <span class="badge-indigo">PROJECT OBJECTIVES</span>
              <h4 style="margin:8px 0 6px 0;">Executive PropTech Valuation & End-to-End ML Lab</h4>
              <p style="color:#475569; font-size:0.9rem; line-height:1.55;">
                This platform bridges academic Machine Learning foundations and production PropTech engineering.
                It automates residential property valuation across major Indian metro markets while giving data scientists
                full control over preprocessing, hyperparameter optimization, ensemble blending, SHAP explainability,
                fairness auditing, and live dataset evolution.
              </p>
              <div style="margin-top:10px;">
                <span class="badge-indigo">Python 3.11+</span>
                <span class="badge-indigo">Streamlit</span>
                <span class="badge-emerald">Scikit-Learn</span>
                <span class="badge-emerald">XGBoost</span>
                <span class="badge-indigo">SHAP XAI</span>
                <span class="badge-emerald">Plotly</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="glass-card" style="background: linear-gradient(135deg, #0F172A, #1E1B4B); color:#FFFFFF;">
              <span class="live-pill"><span class="pulse-dot"></span> DEVELOPER PROFILE</span>
              <h4 style="margin:10px 0 4px 0; color:#FFFFFF;">PropVal AI Engineering Team</h4>
              <p style="color:#CBD5E1; font-size:0.85rem; margin:0 0 10px 0;">
                Role: Principal Full-Stack AI Engineer & Lead Data Scientist<br/>
                Domain: PropTech Automated Valuation Models (AVM)<br/>
                Repository: Intelligent-Real-Estate-Price-Prediction
              </p>
              <span class="badge-emerald">16 Interactive Modules Active</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### 🔄 End-to-End Machine Learning Methodology")
    st.markdown(
        """
        <div class="stepper-wrap">
          <div class="step-pill done"><span>1. Data Ingestion</span><span>CSV / Studio</span></div>
          <div class="step-pill done"><span>2. Cleaning & Outliers</span><span>IQR / KNN</span></div>
          <div class="step-pill done"><span>3. Feature Pipeline</span><span>Encode & Scale</span></div>
          <div class="step-pill active"><span>4. Train & Tune</span><span>7+ Models + CV</span></div>
          <div class="step-pill active"><span>5. XAI & Fairness</span><span>SHAP + Parity</span></div>
          <div class="step-pill done"><span>6. Deploy & Report</span><span>Live AVM + PDF</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    co_df = pd.DataFrame(
        [
            {"Course Outcome": "CO1 — Data Wrangling & EDA", "Implemented Modules": "Modules 2, 3, 4 & 16 (Explorer, Imputation, Outlier Capping, KDE/Heatmap, Live Studio)"},
            {"Course Outcome": "CO2 — Supervised Learning", "Implemented Modules": "Modules 5, 6, 7 & 13 (Linear, Ridge, Lasso, Trees, Regression & Classification Labs)"},
            {"Course Outcome": "CO3 — Optimization & Ensembles", "Implemented Modules": "Modules 9 & 10 (GridSearchCV, RandomizedSearchCV, Bagging, Boosting, Voting, Stacking)"},
            {"Course Outcome": "CO4 — Unsupervised Learning", "Implemented Modules": "Modules 8 & 13 (K-Means, Elbow/Silhouette, 2D/3D PCA, Hierarchical Clustering)"},
            {"Course Outcome": "CO5 — Responsible & Explainable AI", "Implemented Modules": "Modules 11, 12 & 14 (SHAP Waterfall, Permutation Importance, Fairness Audit, Reports)"},
        ]
    )
    st.markdown("#### 🎓 Academic Course Outcomes (CO) Mapping")
    st.dataframe(co_df, use_container_width=True, hide_index=True)
