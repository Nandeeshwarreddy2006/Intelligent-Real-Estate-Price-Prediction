"""Modular preprocessing pipeline for real estate valuation datasets."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

try:
    from sklearn.preprocessing import TargetEncoder
    HAS_TARGET_ENCODER = True
except ImportError:  # pragma: no cover
    HAS_TARGET_ENCODER = False


DEFAULT_ID_COLUMNS = {"Property_ID", "id", "ID"}


@dataclass
class PreprocessingConfig:
    """Configuration options for the interactive data preprocessing pipeline."""

    impute_strategy: str = "Median"          # Mean | Median | KNN
    remove_duplicates: bool = True
    outlier_method: str = "IQR Capping"      # None | IQR Capping | Z-Score Capping
    outlier_threshold: float = 1.5
    encoding_method: str = "One-Hot Encoding"  # One-Hot Encoding | Target Encoding
    scaling_method: str = "StandardScaler"   # StandardScaler | MinMaxScaler | RobustScaler
    test_size: float = 0.20
    random_state: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def identify_feature_columns(
    df: pd.DataFrame, target_col: str = "Price_Lakhs"
) -> Tuple[List[str], List[str]]:
    """Separate numeric and categorical predictor columns, excluding IDs and target."""
    usable = [c for c in df.columns if c not in DEFAULT_ID_COLUMNS and c != target_col]
    numeric_cols = [c for c in usable if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in usable if c not in numeric_cols]
    return numeric_cols, categorical_cols


def _cap_outliers_iqr(series: pd.Series, factor: float = 1.5) -> Tuple[pd.Series, int]:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0 or pd.isna(iqr):
        return series, 0
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    capped_mask = (series < lower) | (series > upper)
    return series.clip(lower=lower, upper=upper), int(capped_mask.sum())


def _cap_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> Tuple[pd.Series, int]:
    mean = series.mean()
    std = series.std()
    if std == 0 or pd.isna(std):
        return series, 0
    lower = mean - threshold * std
    upper = mean + threshold * std
    capped_mask = (series < lower) | (series > upper)
    return series.clip(lower=lower, upper=upper), int(capped_mask.sum())


def build_sklearn_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    config: PreprocessingConfig,
) -> ColumnTransformer:
    """Create an unfitted scikit-learn ColumnTransformer matching the user config."""
    if config.impute_strategy == "Mean":
        num_imputer = SimpleImputer(strategy="mean")
    elif config.impute_strategy == "KNN":
        num_imputer = KNNImputer(n_neighbors=5)
    else:
        num_imputer = SimpleImputer(strategy="median")

    if config.scaling_method == "MinMaxScaler":
        scaler = MinMaxScaler()
    elif config.scaling_method == "RobustScaler":
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()

    num_pipeline = Pipeline(
        steps=[
            ("imputer", num_imputer),
            ("scaler", scaler),
        ]
    )

    if config.encoding_method == "Target Encoding" and HAS_TARGET_ENCODER:
        encoder = TargetEncoder(smooth="auto", cv=5, random_state=config.random_state)
    elif config.encoding_method == "Target Encoding":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder),
        ]
    )

    transformers = []
    if numeric_cols:
        transformers.append(("num", num_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", cat_pipeline, categorical_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_transformed_feature_names(
    fitted_preprocessor: ColumnTransformer,
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> List[str]:
    """Extract clean output feature names from a fitted ColumnTransformer."""
    try:
        return list(fitted_preprocessor.get_feature_names_out())
    except Exception:
        names = list(numeric_cols)
        if categorical_cols:
            names.extend(categorical_cols)
        return names


def clean_and_split_data(
    raw_df: pd.DataFrame,
    config: PreprocessingConfig,
    target_col: str = "Price_Lakhs",
) -> Dict[str, Any]:
    """Execute cleaning, outlier handling, train-test split, and transformer fitting."""
    df = raw_df.copy()
    raw_shape = df.shape
    missing_before = int(df.isna().sum().sum())

    # Drop rows with missing target
    df = df.dropna(subset=[target_col]).reset_index(drop=True)

    # Duplicate handling
    duplicates_removed = 0
    if config.remove_duplicates:
        before_dup = len(df)
        subset_cols = [c for c in df.columns if c not in DEFAULT_ID_COLUMNS]
        df = df.drop_duplicates(subset=subset_cols).reset_index(drop=True)
        duplicates_removed = before_dup - len(df)

    numeric_cols, categorical_cols = identify_feature_columns(df, target_col=target_col)

    # Clean-table imputation copy for EDA/Clustering/Fairness visualizations
    cleaned_df = df.copy()
    for col in numeric_cols:
        if cleaned_df[col].isna().any():
            fill_val = (
                cleaned_df[col].mean()
                if config.impute_strategy == "Mean"
                else cleaned_df[col].median()
            )
            cleaned_df[col] = cleaned_df[col].fillna(fill_val)
    for col in categorical_cols:
        if cleaned_df[col].isna().any():
            mode_vals = cleaned_df[col].mode(dropna=True)
            fill_val = mode_vals.iloc[0] if len(mode_vals) > 0 else "Unknown"
            cleaned_df[col] = cleaned_df[col].fillna(fill_val)

    # Outlier capping on continuous numeric columns (skip binary 0/1 flags)
    outliers_capped = 0
    continuous_cols = [
        c
        for c in numeric_cols
        if cleaned_df[c].nunique(dropna=True) > 2
    ] + [target_col]

    if config.outlier_method != "None":
        for col in continuous_cols:
            if config.outlier_method == "IQR Capping":
                capped_s, count = _cap_outliers_iqr(
                    cleaned_df[col], factor=config.outlier_threshold
                )
            else:
                capped_s, count = _cap_outliers_zscore(
                    cleaned_df[col], threshold=config.outlier_threshold
                )
            cleaned_df[col] = capped_s
            if col in df.columns:
                # Also apply same capping to modeling df where non-null
                non_null = df[col].notna()
                if config.outlier_method == "IQR Capping":
                    s_cap, _ = _cap_outliers_iqr(df.loc[non_null, col], factor=config.outlier_threshold)
                else:
                    s_cap, _ = _cap_outliers_zscore(df.loc[non_null, col], threshold=config.outlier_threshold)
                df.loc[non_null, col] = s_cap
            outliers_capped += count

    feature_cols = numeric_cols + categorical_cols
    X = df[feature_cols].copy()
    y = df[target_col].astype(float).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(config.test_size),
        random_state=int(config.random_state),
    )

    preprocessor = build_sklearn_preprocessor(numeric_cols, categorical_cols, config)
    fitted_preprocessor = build_sklearn_preprocessor(numeric_cols, categorical_cols, config)
    X_train_trans = fitted_preprocessor.fit_transform(X_train, y_train)
    X_test_trans = fitted_preprocessor.transform(X_test)
    transformed_names = get_transformed_feature_names(
        fitted_preprocessor, numeric_cols, categorical_cols
    )

    missing_after = int(cleaned_df.isna().sum().sum())

    return {
        "raw_shape": raw_shape,
        "cleaned_shape": cleaned_df.shape,
        "duplicates_removed": duplicates_removed,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "outliers_capped": outliers_capped,
        "cleaned_df": cleaned_df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "feature_columns": feature_cols,
        "preprocessor": preprocessor,
        "fitted_preprocessor": fitted_preprocessor,
        "X_train_transformed": X_train_trans,
        "X_test_transformed": X_test_trans,
        "transformed_feature_names": transformed_names,
        "config": config,
    }
