"""Explainable AI (Feature Importance, Permutation, SHAP) and AI Ethics & Fairness audits."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error


def compute_global_feature_importance(
    pipeline: Any,
    transformed_names: List[str],
    top_n: int = 15,
) -> pd.DataFrame:
    """Extract normalized global feature importances from tree or linear pipelines."""
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw_imp = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        raw_imp = np.ones(len(transformed_names), dtype=float)

    n = min(len(raw_imp), len(transformed_names))
    df = pd.DataFrame(
        {
            "Feature": transformed_names[:n],
            "Importance": raw_imp[:n],
        }
    )
    total = df["Importance"].sum()
    if total > 0:
        df["Importance_Pct"] = (df["Importance"] / total) * 100.0
    else:
        df["Importance_Pct"] = 0.0
    return df.sort_values("Importance_Pct", ascending=False).head(top_n).reset_index(drop=True)


def compute_permutation_importance_df(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 6,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation importance on original raw feature columns with error bars."""
    sample_n = min(len(X_test), 300)
    X_s = X_test.iloc[:sample_n]
    y_s = y_test.iloc[:sample_n]
    perm = permutation_importance(
        pipeline, X_s, y_s, n_repeats=n_repeats, random_state=random_state, n_jobs=1
    )
    df = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "Importance_Mean": perm.importances_mean,
            "Importance_Std": perm.importances_std,
        }
    )
    return df.sort_values("Importance_Mean", ascending=False).reset_index(drop=True)


def compute_local_shap_explanation(
    pipeline: Any,
    X_background: pd.DataFrame,
    instance_df: pd.DataFrame,
    transformed_names: List[str],
    top_k: int = 12,
) -> Dict[str, Any]:
    """Compute local SHAP values for a single property prediction."""
    prep = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    bg_sample = X_background.iloc[: min(80, len(X_background))]
    X_bg_tr = np.asarray(prep.transform(bg_sample), dtype=float)
    X_inst_tr = np.asarray(prep.transform(instance_df), dtype=float)

    n_cols = X_inst_tr.shape[1]
    names = (
        transformed_names[:n_cols]
        if len(transformed_names) >= n_cols
        else [f"Feature_{i}" for i in range(n_cols)]
    )

    try:
        model_cls = type(model).__name__
        if any(k in model_cls for k in ("Tree", "Forest", "Boosting", "XGB")):
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_inst_tr)
            base_val = explainer.expected_value
        elif hasattr(model, "coef_"):
            explainer = shap.LinearExplainer(model, X_bg_tr)
            shap_vals = explainer.shap_values(X_inst_tr)
            base_val = explainer.expected_value
        else:
            explainer = shap.KernelExplainer(model.predict, X_bg_tr[:35])
            shap_vals = explainer.shap_values(X_inst_tr, nsamples=60)
            base_val = explainer.expected_value
    except Exception:
        explainer = shap.KernelExplainer(model.predict, X_bg_tr[:30])
        shap_vals = explainer.shap_values(X_inst_tr, nsamples=50)
        base_val = explainer.expected_value

    sv = np.asarray(shap_vals, dtype=float).reshape(-1)[:n_cols]
    if isinstance(base_val, (list, np.ndarray)):
        base_scalar = float(np.asarray(base_val).ravel()[0])
    else:
        base_scalar = float(base_val)

    pred_val = float(model.predict(X_inst_tr)[0])

    contrib_df = pd.DataFrame(
        {
            "Feature": names,
            "Feature_Value": np.round(X_inst_tr[0], 3),
            "SHAP_Impact_Lakhs": np.round(sv, 3),
            "Abs_Impact": np.abs(sv),
        }
    ).sort_values("Abs_Impact", ascending=False)

    top_df = contrib_df.head(top_k).copy()
    other_sum = float(contrib_df.iloc[top_k:]["SHAP_Impact_Lakhs"].sum()) if len(contrib_df) > top_k else 0.0

    return {
        "base_value": round(base_scalar, 2),
        "predicted_value": round(pred_val, 2),
        "other_impact": round(other_sum, 3),
        "contributions": top_df.reset_index(drop=True),
    }


def compute_fairness_audit(
    pipeline: Any,
    cleaned_df: pd.DataFrame,
    feature_columns: List[str],
    target_col: str = "Price_Lakhs",
) -> Dict[str, Any]:
    """Evaluate subgroup prediction error parity across cities and price tiers."""
    X = cleaned_df[feature_columns]
    y_true = cleaned_df[target_col].to_numpy(dtype=float)
    y_pred = pipeline.predict(X)

    audit_df = cleaned_df.copy()
    audit_df["Predicted_Lakhs"] = y_pred
    audit_df["Abs_Error"] = np.abs(y_true - y_pred)
    audit_df["Signed_Error"] = y_pred - y_true  # + means overpredicted
    audit_df["Pct_Error"] = (audit_df["Abs_Error"] / np.clip(y_true, 1.0, None)) * 100.0

    # Subgroup 1: City parity
    city_rows = []
    if "City" in audit_df.columns:
        for city, grp in audit_df.groupby("City"):
            city_rows.append(
                {
                    "Subgroup": city,
                    "Count": len(grp),
                    "Mean_Actual_L": round(float(grp[target_col].mean()), 2),
                    "MAE_L": round(float(mean_absolute_error(grp[target_col], grp["Predicted_Lakhs"])), 2),
                    "RMSE_L": round(float(np.sqrt(mean_squared_error(grp[target_col], grp["Predicted_Lakhs"]))), 2),
                    "Mean_Bias_L": round(float(grp["Signed_Error"].mean()), 2),
                    "MAPE_Pct": round(float(grp["Pct_Error"].mean()), 2),
                }
            )
    city_fairness = pd.DataFrame(city_rows).sort_values("MAE_L")

    # Subgroup 2: Price Bracket parity
    bins = [0, 75, 150, 300, 10000]
    labels = ["Budget (<75L)", "Mid-Segment (75-150L)", "Luxury (150-300L)", "Ultra-Luxury (300L+)"]
    audit_df["Price_Bracket"] = pd.cut(audit_df[target_col], bins=bins, labels=labels, include_lowest=True)
    bracket_rows = []
    for br, grp in audit_df.groupby("Price_Bracket", observed=False):
        if len(grp) == 0:
            continue
        bracket_rows.append(
            {
                "Price_Bracket": str(br),
                "Count": len(grp),
                "MAE_L": round(float(mean_absolute_error(grp[target_col], grp["Predicted_Lakhs"])), 2),
                "Mean_Bias_L": round(float(grp["Signed_Error"].mean()), 2),
                "MAPE_Pct": round(float(grp["Pct_Error"].mean()), 2),
            }
        )
    bracket_fairness = pd.DataFrame(bracket_rows)

    if len(city_fairness) > 0 and city_fairness["MAPE_Pct"].min() > 0:
        disparity_ratio = round(
            float(city_fairness["MAPE_Pct"].max() / city_fairness["MAPE_Pct"].min()), 2
        )
    else:
        disparity_ratio = 1.0

    # PII & Privacy scan
    sensitive_keywords = {"name", "email", "phone", "aadhaar", "pan", "ssn", "owner", "address"}
    flagged_pii = [
        c for c in cleaned_df.columns if any(k in c.lower() for k in sensitive_keywords)
    ]

    return {
        "city_fairness": city_fairness,
        "bracket_fairness": bracket_fairness,
        "disparity_ratio": disparity_ratio,
        "flagged_pii_columns": flagged_pii,
        "audit_df": audit_df,
    }
