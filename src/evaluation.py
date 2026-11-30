"""Model evaluation, cross-validation, residual diagnostics, and lab metrics."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import KFold, cross_val_score


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    n_features: int,
) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, R2, Adjusted R2, and MAPE."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_arr, y_pred_arr))

    n = len(y_true_arr)
    if n - n_features - 1 > 0:
        adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1))
    else:
        adj_r2 = r2

    denom = np.where(np.abs(y_true_arr) < 1e-6, 1e-6, np.abs(y_true_arr))
    mape = float(np.mean(np.abs((y_true_arr - y_pred_arr) / denom)) * 100.0)

    return {
        "MAE": round(mae, 3),
        "MSE": round(mse, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4),
        "Adjusted_R2": round(adj_r2, 4),
        "MAPE_Pct": round(mape, 2),
    }


def compute_residual_diagnostics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> Dict[str, np.ndarray]:
    """Compute residuals, standardized residuals, and Normal Q-Q coordinates."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    residuals = y_true_arr - y_pred_arr

    std_res = (residuals - np.mean(residuals)) / (np.std(residuals) + 1e-8)
    (osm, osr), (slope, intercept, _) = stats.probplot(std_res, dist="norm")

    return {
        "y_true": y_true_arr,
        "y_pred": y_pred_arr,
        "residuals": residuals,
        "std_residuals": std_res,
        "qq_theoretical": np.asarray(osm),
        "qq_sample": np.asarray(osr),
        "qq_fit_y": slope * np.asarray(osm) + intercept,
    }


def run_kfold_cv(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run K-Fold cross-validation returning R2 and RMSE arrays."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    r2_scores = cross_val_score(pipeline, X, y, cv=kf, scoring="r2", n_jobs=1)
    neg_rmse = cross_val_score(
        pipeline, X, y, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=1
    )
    rmse_scores = -neg_rmse

    return {
        "folds": [f"Fold {i + 1}" for i in range(n_splits)],
        "r2_scores": np.round(r2_scores, 4),
        "rmse_scores": np.round(rmse_scores, 3),
        "mean_r2": float(np.mean(r2_scores)),
        "std_r2": float(np.std(r2_scores)),
        "mean_rmse": float(np.mean(rmse_scores)),
        "std_rmse": float(np.std(rmse_scores)),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute binary classification metrics, confusion matrix, and ROC curve."""
    y_pred = (y_prob >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred)

    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm,
        "fpr": fpr,
        "tpr": tpr,
    }


def evaluate_clustering_silhouette(
    features: np.ndarray, labels: np.ndarray
) -> float:
    """Safely compute Silhouette Score when at least 2 clusters exist."""
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(features):
        return 0.0
    return round(float(silhouette_score(features, labels)), 4)
