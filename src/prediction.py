"""Single-property valuation, confidence intervals, benchmarks, and 5-year appreciation forecast."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def format_inr_currency(lakhs: float) -> str:
    """Format INR Lakhs cleanly as Lakhs or Crores."""
    if lakhs >= 100.0:
        return f"₹{lakhs / 100.0:.2f} Cr"
    return f"₹{lakhs:.2f} L"


def build_input_dataframe(
    inputs: Dict[str, Any],
    expected_columns: List[str],
    reference_df: pd.DataFrame,
) -> pd.DataFrame:
    """Align user configurator inputs with exact training feature schema."""
    row: Dict[str, Any] = {}
    for col in expected_columns:
        if col in inputs:
            row[col] = inputs[col]
        elif col in reference_df.columns:
            if pd.api.types.is_numeric_dtype(reference_df[col]):
                row[col] = float(reference_df[col].median())
            else:
                mode_vals = reference_df[col].mode(dropna=True)
                row[col] = mode_vals.iloc[0] if len(mode_vals) > 0 else "Unknown"
        else:
            row[col] = 0.0
    return pd.DataFrame([row], columns=expected_columns)


def predict_property_valuation(
    pipeline: Any,
    input_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    model_rmse: float,
    city: str,
    area_sqft: float,
) -> Dict[str, Any]:
    """Predict property price, 90% confidence interval, city rate benchmark, and 5-yr forecast."""
    pred_lakhs = float(max(12.0, pipeline.predict(input_df)[0]))

    # Uncertainty margin derived from model RMSE and tree spread if RandomForest
    margin = max(model_rmse * 1.28, pred_lakhs * 0.065)
    try:
        model_step = pipeline.named_steps.get("model")
        prep_step = pipeline.named_steps.get("preprocessor")
        if hasattr(model_step, "estimators_") and prep_step is not None and not isinstance(
            model_step.estimators_, np.ndarray
        ):
            X_tr = prep_step.transform(input_df)
            tree_preds = np.array([t.predict(X_tr)[0] for t in model_step.estimators_])
            tree_std = float(np.std(tree_preds))
            margin = max(margin * 0.65, tree_std * 1.64)
    except Exception:
        pass

    low_lakhs = max(10.0, pred_lakhs - margin)
    high_lakhs = pred_lakhs + margin

    price_per_sqft = (pred_lakhs * 100000.0) / max(area_sqft, 1.0)
    city_slice = reference_df[reference_df["City"] == city] if "City" in reference_df.columns else reference_df
    if len(city_slice) > 0 and "Area_SqFt" in city_slice.columns and "Price_Lakhs" in city_slice.columns:
        city_avg_ppsf = float(
            ((city_slice["Price_Lakhs"] * 100000.0) / city_slice["Area_SqFt"].clip(lower=1)).mean()
        )
    else:
        city_avg_ppsf = price_per_sqft

    pct_vs_city = ((price_per_sqft - city_avg_ppsf) / max(city_avg_ppsf, 1.0)) * 100.0

    # 5-Year appreciation projections (Conservative 5.5%, Base 8.2%, Bullish 11.4% CAGR)
    years = [0, 1, 2, 3, 4, 5]
    projection_df = pd.DataFrame(
        {
            "Year": [f"Year {y}" if y > 0 else "Current" for y in years],
            "Conservative (5.5% CAGR)": [round(pred_lakhs * (1.055 ** y), 2) for y in years],
            "Expected (8.2% CAGR)": [round(pred_lakhs * (1.082 ** y), 2) for y in years],
            "Bullish (11.4% CAGR)": [round(pred_lakhs * (1.114 ** y), 2) for y in years],
        }
    )

    return {
        "predicted_lakhs": round(pred_lakhs, 2),
        "formatted_price": format_inr_currency(pred_lakhs),
        "ci_low_lakhs": round(low_lakhs, 2),
        "ci_high_lakhs": round(high_lakhs, 2),
        "price_per_sqft": round(price_per_sqft, 0),
        "city_avg_ppsf": round(city_avg_ppsf, 0),
        "pct_vs_city": round(pct_vs_city, 1),
        "projection_df": projection_df,
    }
