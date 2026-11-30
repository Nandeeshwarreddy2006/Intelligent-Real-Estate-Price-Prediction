"""Model training, benchmarking, ensemble learning, hyperparameter tuning, and clustering."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.evaluation import compute_regression_metrics


def get_base_model_catalog(random_state: int = 42) -> Dict[str, Any]:
    """Return dictionary of benchmark regression estimators."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=5.0, random_state=random_state),
        "Lasso Regression": Lasso(alpha=0.15, max_iter=5000, random_state=random_state),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=4, random_state=random_state),
        "Random Forest": RandomForestRegressor(
            n_estimators=160, max_depth=14, min_samples_leaf=2, random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=160, learning_rate=0.07, max_depth=4, random_state=random_state
        ),
        "XGBoost": XGBRegressor(
            n_estimators=180,
            learning_rate=0.07,
            max_depth=5,
            subsample=0.88,
            colsample_bytree=0.88,
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
        ),
    }


def train_single_pipeline(
    name: str,
    estimator: Any,
    preprocessor: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_features: int,
) -> Dict[str, Any]:
    """Fit a preprocessing + model pipeline and evaluate on the test set."""
    pipe = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("model", clone(estimator)),
        ]
    )
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_ms = (time.perf_counter() - t0) * 1000.0

    y_pred_test = pipe.predict(X_test)
    y_pred_train = pipe.predict(X_train)
    metrics = compute_regression_metrics(y_test, y_pred_test, n_features=n_features)
    train_metrics = compute_regression_metrics(y_train, y_pred_train, n_features=n_features)

    return {
        "name": name,
        "pipeline": pipe,
        "metrics": metrics,
        "train_r2": train_metrics["R2"],
        "train_time_ms": round(train_ms, 2),
        "y_pred": y_pred_test,
    }


def train_all_benchmark_models(
    prep_bundle: Dict[str, Any],
    selected_models: Optional[List[str]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame]:
    """Train all selected regression models and return results + leaderboard DataFrame."""
    catalog = get_base_model_catalog(random_state=prep_bundle["config"].random_state)
    if selected_models:
        catalog = {k: v for k, v in catalog.items() if k in selected_models}

    X_train = prep_bundle["X_train"]
    y_train = prep_bundle["y_train"]
    X_test = prep_bundle["X_test"]
    y_test = prep_bundle["y_test"]
    preprocessor = prep_bundle["preprocessor"]
    n_features = len(prep_bundle["transformed_feature_names"])

    trained: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []

    total = len(catalog)
    for idx, (name, est) in enumerate(catalog.items(), start=1):
        if progress_cb:
            progress_cb(idx, total, name)
        res = train_single_pipeline(
            name, est, preprocessor, X_train, y_train, X_test, y_test, n_features
        )
        trained[name] = res
        rows.append(
            {
                "Model": name,
                "R2": res["metrics"]["R2"],
                "Adjusted_R2": res["metrics"]["Adjusted_R2"],
                "RMSE": res["metrics"]["RMSE"],
                "MAE": res["metrics"]["MAE"],
                "MAPE_Pct": res["metrics"]["MAPE_Pct"],
                "Train_R2": res["train_r2"],
                "Train_Time_ms": res["train_time_ms"],
            }
        )

    leaderboard = (
        pd.DataFrame(rows)
        .sort_values(by=["R2", "RMSE"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return trained, leaderboard


def persist_core_models(
    trained_models: Dict[str, Dict[str, Any]],
    models_dir: Path,
    feature_columns: List[str],
) -> None:
    """Save core scikit-learn pipelines (.pkl) and metadata JSON to `models/`."""
    models_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "Linear Regression": "linear_regression.pkl",
        "Decision Tree": "decision_tree.pkl",
        "Random Forest": "random_forest.pkl",
    }
    metadata: Dict[str, Any] = {
        "feature_columns": feature_columns,
        "models": {},
    }
    for model_name, filename in mapping.items():
        if model_name in trained_models:
            joblib.dump(trained_models[model_name]["pipeline"], models_dir / filename)
            metadata["models"][model_name] = {
                "file": filename,
                "metrics": trained_models[model_name]["metrics"],
                "train_time_ms": trained_models[model_name]["train_time_ms"],
            }

    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def train_ensemble_suite(
    prep_bundle: Dict[str, Any],
    n_estimators: int = 120,
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame]:
    """Train and compare Bagging, Random Forest, AdaBoost, Gradient Boosting, Voting, and Stacking."""
    seed = prep_bundle["config"].random_state
    X_train = prep_bundle["X_train"]
    y_train = prep_bundle["y_train"]
    X_test = prep_bundle["X_test"]
    y_test = prep_bundle["y_test"]
    preprocessor = prep_bundle["preprocessor"]
    n_features = len(prep_bundle["transformed_feature_names"])

    estimators: Dict[str, Any] = {
        "Single Decision Tree (Baseline)": DecisionTreeRegressor(
            max_depth=12, random_state=seed
        ),
        "Bagging Regressor": BaggingRegressor(
            estimator=DecisionTreeRegressor(max_depth=12, random_state=seed),
            n_estimators=max(20, n_estimators // 2),
            random_state=seed,
            n_jobs=1,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=n_estimators, max_depth=14, random_state=seed, n_jobs=-1
        ),
        "AdaBoost Regressor": AdaBoostRegressor(
            estimator=DecisionTreeRegressor(max_depth=5, random_state=seed),
            n_estimators=max(40, n_estimators // 2),
            learning_rate=0.08,
            random_state=seed,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=n_estimators, learning_rate=0.07, max_depth=4, random_state=seed
        ),
        "Voting Regressor (RF+GB+XGB)": VotingRegressor(
            estimators=[
                (
                    "rf",
                    RandomForestRegressor(
                        n_estimators=n_estimators, max_depth=14, random_state=seed, n_jobs=-1
                    ),
                ),
                (
                    "gb",
                    GradientBoostingRegressor(
                        n_estimators=n_estimators, learning_rate=0.07, max_depth=4, random_state=seed
                    ),
                ),
                (
                    "xgb",
                    XGBRegressor(
                        n_estimators=n_estimators,
                        learning_rate=0.07,
                        max_depth=5,
                        random_state=seed,
                        n_jobs=1,
                        verbosity=0,
                    ),
                ),
            ]
        ),
        "Stacking Regressor": StackingRegressor(
            estimators=[
                (
                    "rf",
                    RandomForestRegressor(
                        n_estimators=max(60, n_estimators // 2), max_depth=12, random_state=seed, n_jobs=-1
                    ),
                ),
                (
                    "gb",
                    GradientBoostingRegressor(
                        n_estimators=max(60, n_estimators // 2), learning_rate=0.07, max_depth=4, random_state=seed
                    ),
                ),
                ("ridge", Ridge(alpha=5.0, random_state=seed)),
            ],
            final_estimator=Ridge(alpha=1.0),
            cv=3,
        ),
    }

    results: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    for name, est in estimators.items():
        res = train_single_pipeline(
            name, est, preprocessor, X_train, y_train, X_test, y_test, n_features
        )
        results[name] = res
        rows.append(
            {
                "Ensemble_Method": name,
                "R2": res["metrics"]["R2"],
                "RMSE": res["metrics"]["RMSE"],
                "MAE": res["metrics"]["MAE"],
                "Train_Time_ms": res["train_time_ms"],
            }
        )

    df = (
        pd.DataFrame(rows)
        .sort_values(by=["R2", "RMSE"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return results, df


def run_hyperparameter_tuning(
    prep_bundle: Dict[str, Any],
    model_name: str,
    search_method: str,
    param_grid: Dict[str, List[Any]],
    cv_folds: int = 3,
    n_iter: int = 8,
) -> Dict[str, Any]:
    """Run GridSearchCV or RandomizedSearchCV and compare against baseline model."""
    seed = prep_bundle["config"].random_state
    X_train = prep_bundle["X_train"]
    y_train = prep_bundle["y_train"]
    X_test = prep_bundle["X_test"]
    y_test = prep_bundle["y_test"]
    preprocessor = prep_bundle["preprocessor"]
    n_features = len(prep_bundle["transformed_feature_names"])

    base_map = {
        "Random Forest": RandomForestRegressor(random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=seed),
        "XGBoost": XGBRegressor(random_state=seed, n_jobs=1, verbosity=0),
        "Decision Tree": DecisionTreeRegressor(random_state=seed),
        "Ridge Regression": Ridge(random_state=seed),
    }
    base_estimator = base_map[model_name]

    # Fit baseline
    baseline_pipe = Pipeline(
        [("preprocessor", clone(preprocessor)), ("model", clone(base_estimator))]
    )
    baseline_pipe.fit(X_train, y_train)
    baseline_metrics = compute_regression_metrics(
        y_test, baseline_pipe.predict(X_test), n_features=n_features
    )

    prefixed_grid = {f"model__{k}": v for k, v in param_grid.items()}
    search_pipe = Pipeline(
        [("preprocessor", clone(preprocessor)), ("model", clone(base_estimator))]
    )

    t0 = time.perf_counter()
    if search_method == "RandomizedSearchCV":
        total_combos = int(np.prod([len(v) for v in prefixed_grid.values()]))
        search = RandomizedSearchCV(
            estimator=search_pipe,
            param_distributions=prefixed_grid,
            n_iter=min(n_iter, max(1, total_combos)),
            cv=cv_folds,
            scoring="r2",
            random_state=seed,
            n_jobs=1,
            return_train_score=True,
        )
    else:
        search = GridSearchCV(
            estimator=search_pipe,
            param_grid=prefixed_grid,
            cv=cv_folds,
            scoring="r2",
            n_jobs=1,
            return_train_score=True,
        )

    search.fit(X_train, y_train)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    best_pipe = search.best_estimator_
    tuned_metrics = compute_regression_metrics(
        y_test, best_pipe.predict(X_test), n_features=n_features
    )

    clean_best_params = {
        k.replace("model__", ""): v for k, v in search.best_params_.items()
    }
    cv_df = pd.DataFrame(search.cv_results_).sort_values(
        by="rank_test_score"
    ).head(15)

    return {
        "model_name": model_name,
        "search_method": search_method,
        "best_params": clean_best_params,
        "best_cv_r2": round(float(search.best_score_), 4),
        "baseline_metrics": baseline_metrics,
        "tuned_metrics": tuned_metrics,
        "tuned_pipeline": best_pipe,
        "elapsed_ms": elapsed_ms,
        "cv_results_df": cv_df,
    }


def run_clustering_and_pca(
    cleaned_df: pd.DataFrame,
    numeric_cols: List[str],
    n_clusters: int = 4,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run Elbow/Silhouette scan, K-Means segmentation, and 3D PCA projection."""
    cluster_cols = [c for c in numeric_cols if c in cleaned_df.columns]
    if "Price_Lakhs" in cleaned_df.columns and "Price_Lakhs" not in cluster_cols:
        cluster_cols.append("Price_Lakhs")

    X_num = cleaned_df[cluster_cols].copy().fillna(cleaned_df[cluster_cols].median())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_num)

    k_range = list(range(2, 9))
    inertias: List[float] = []
    silhouettes: List[float] = []
    for k in k_range:
        km_tmp = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels_tmp = km_tmp.fit_predict(X_scaled)
        inertias.append(round(float(km_tmp.inertia_), 2))
        silhouettes.append(round(float(silhouette_score(X_scaled, labels_tmp)), 4))

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    cluster_ids = kmeans.fit_predict(X_scaled)

    # Order clusters by average property price so segment names are semantically accurate
    temp_df = cleaned_df.copy()
    temp_df["_cluster"] = cluster_ids
    order = (
        temp_df.groupby("_cluster")["Price_Lakhs"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    tier_palette = [
        "Budget",
        "Mid-Segment",
        "Premium",
        "Luxury",
        "Ultra-Luxury",
        "Trophy Estate",
        "Signature",
        "Elite",
    ]
    label_map = {cid: tier_palette[idx] for idx, cid in enumerate(order)}
    temp_df["Market_Segment"] = temp_df["_cluster"].map(label_map)

    n_comp = min(3, X_scaled.shape[1])
    pca = PCA(n_components=n_comp, random_state=random_state)
    pcs = pca.fit_transform(X_scaled)
    for i in range(n_comp):
        temp_df[f"PC{i + 1}"] = pcs[:, i]
    if n_comp < 3:
        temp_df["PC3"] = 0.0

    profile_cols = [
        c
        for c in ["Area_SqFt", "BHK", "Property_Age_Years", "Distance_Metro_km", "Price_Lakhs"]
        if c in temp_df.columns
    ]
    segment_summary = (
        temp_df.groupby("Market_Segment")[profile_cols]
        .agg(["count", "mean"])
        .round(2)
    )
    segment_summary.columns = [f"{a}_{b}" for a, b in segment_summary.columns]
    segment_summary = segment_summary.reset_index()

    return {
        "k_range": k_range,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "chosen_silhouette": silhouettes[k_range.index(n_clusters)] if n_clusters in k_range else 0.0,
        "clustered_df": temp_df,
        "explained_variance": np.round(pca.explained_variance_ratio_ * 100.0, 2),
        "segment_summary": segment_summary,
    }


def run_practical_lab_experiments(
    cleaned_df: pd.DataFrame,
    numeric_cols: List[str],
    test_size: float = 0.25,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Provide classification (Affordable vs Premium) and agglomerative clustering outputs."""
    from sklearn.model_selection import train_test_split

    df = cleaned_df.copy()
    median_price = df["Price_Lakhs"].median()
    df["Price_Tier"] = (df["Price_Lakhs"] >= median_price).astype(int)

    usable_num = [c for c in numeric_cols if c != "Price_Lakhs" and c in df.columns]
    X = df[usable_num].fillna(df[usable_num].median())
    y = df["Price_Tier"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    clf_lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
    clf_rf = RandomForestClassifier(n_estimators=120, max_depth=10, random_state=random_state)
    clf_lr.fit(X_train, y_train)
    clf_rf.fit(X_train, y_train)

    # Agglomerative vs K-Means on top 2 numeric features
    pair_cols = [c for c in ["Area_SqFt", "Distance_Metro_km"] if c in df.columns]
    if len(pair_cols) < 2:
        pair_cols = usable_num[:2]
    X_pair = StandardScaler().fit_transform(df[pair_cols].fillna(df[pair_cols].median()))
    agg_labels = AgglomerativeClustering(n_clusters=3).fit_predict(X_pair)
    km_labels = KMeans(n_clusters=3, n_init=10, random_state=random_state).fit_predict(X_pair)

    return {
        "median_threshold_lakhs": round(float(median_price), 2),
        "X_test": X_test,
        "y_test": y_test.to_numpy(),
        "lr_probs": clf_lr.predict_proba(X_test)[:, 1],
        "rf_probs": clf_rf.predict_proba(X_test)[:, 1],
        "pair_cols": pair_cols,
        "agg_labels": agg_labels,
        "km_labels": km_labels,
        "pair_df": df[pair_cols + ["Price_Lakhs"]].copy(),
    }
