
"""PropVal AI — Intelligent Real Estate Price Prediction & Machine Learning Workbench."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict


# --------------------------------------------------
# PROJECT PATH CONFIGURATION
# --------------------------------------------------

from pathlib import Path
import sys

# Get the main project directory (where app.py is located)
ROOT_DIR = Path(__file__).resolve().parent

# Get the src folder located beside app.py
SRC_DIR = ROOT_DIR / "src"

# Add project root to Python import path
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Verify src folder exists
if not SRC_DIR.is_dir():
    raise FileNotFoundError(
        f"Source folder not found: {SRC_DIR}. "
        "Make sure src is directly beside app.py."
    )

# Verify Python package initialization file
if not (SRC_DIR / "__init__.py").is_file():
    raise FileNotFoundError(
        "src/__init__.py is missing. "
        "Please upload it inside the src folder."
    )

# Verify important application modules
required_modules = [
    "data_generator.py",
    "evaluation.py",
    "pages_modeling.py",
    "pages_overview.py",
    "pages_trust_lab.py",
    "prediction.py",
    "preprocessing.py",
    "report_generator.py",
    "studio_panel.py",
    "train_model.py",
    "ui_components.py",
    "xai_ethics.py",
]

missing_modules = [
    module for module in required_modules
    if not (SRC_DIR / module).is_file()
]

if missing_modules:
    raise FileNotFoundError(
        "Missing files inside src folder: "
        + ", ".join(missing_modules)
    )

# Project paths are ready

# --------------------------------------------------
# LIBRARY IMPORTS
# --------------------------------------------------

import pandas as pd
import streamlit as st

# --------------------------------------------------
# PROJECT MODULE IMPORTS
# --------------------------------------------------

from src.data_generator import (
    load_or_create_dataset,
    save_default_dataset,
)

from src.pages_modeling import (
    render_clustering_pca,
    render_ensemble_learning,
    render_hyperparameter_tuning,
    render_model_comparison,
    render_model_evaluation,
    render_price_prediction,
)

from src.pages_overview import (
    render_data_preprocessing,
    render_dataset_explorer,
    render_eda_suite,
    render_home_dashboard,
)

from src.pages_trust_lab import (
    render_about_project,
    render_ai_ethics_fairness,
    render_explainable_ai,
    render_ml_practical_lab,
    render_reports_history,
)

from src.preprocessing import (
    PreprocessingConfig,
    clean_and_split_data,
)

from src.studio_panel import render_live_data_feature_studio

from src.train_model import (
    persist_core_models,
    train_all_benchmark_models,
)

from src.ui_components import (
    inject_executive_css,
    render_sidebar_navigation,
)

# --------------------------------------------------
# STREAMLIT CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PropVal AI | Intelligent Real Estate Workbench",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATASET_PATH = ROOT_DIR / "dataset" / "housing.csv"
MODELS_DIR = ROOT_DIR / "models"

# --------------------------------------------------
# DATASET LOADING
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def cached_load_dataset(path_str: str) -> pd.DataFrame:
    """Load default housing CSV with Streamlit caching."""
    return load_or_create_dataset(Path(path_str))


# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def cached_bootstrap_workbench(
    df_hash: str,
    raw_df: pd.DataFrame,
    config_dict: Dict[str, Any],
) -> Dict[str, Any]:

    cfg = PreprocessingConfig(**config_dict)

    prep_bundle = clean_and_split_data(raw_df, cfg)

    trained_models, leaderboard = train_all_benchmark_models(
        prep_bundle
    )

    persist_core_models(
        trained_models,
        MODELS_DIR,
        prep_bundle["feature_columns"],
    )

    return {
        "prep_bundle": prep_bundle,
        "trained_models": trained_models,
        "leaderboard": leaderboard,
    }


# --------------------------------------------------
# INITIAL PREDICTION HISTORY
# --------------------------------------------------

def _seed_initial_history() -> list[Dict[str, Any]]:

    return [
        {
            "Timestamp": "Initial Sample #1",
            "City": "Bengaluru",
            "Locality": "Indiranagar",
            "Property_Type": "Apartment",
            "BHK": 3,
            "Area_SqFt": 1650,
            "Furnishing": "Semi-Furnished",
            "Model_Used": "Random Forest",
            "Predicted_Lakhs": 218.4,
            "Formatted_Price": "₹2.18 Cr",
            "Rate_SqFt": 13236,
        },
        {
            "Timestamp": "Initial Sample #2",
            "City": "Mumbai",
            "Locality": "Powai",
            "Property_Type": "Apartment",
            "BHK": 2,
            "Area_SqFt": 1080,
            "Furnishing": "Fully Furnished",
            "Model_Used": "XGBoost",
            "Predicted_Lakhs": 264.5,
            "Formatted_Price": "₹2.65 Cr",
            "Rate_SqFt": 24491,
        },
    ]


# --------------------------------------------------
# RETRAINING PIPELINE
# --------------------------------------------------

def retrain_pipeline(persist_pkls: bool = False) -> None:

    raw_df = st.session_state["raw_df"]
    cfg = st.session_state["prep_config"]

    prep_bundle = clean_and_split_data(raw_df, cfg)

    trained_models, leaderboard = train_all_benchmark_models(
        prep_bundle
    )

    if persist_pkls:
        persist_core_models(
            trained_models,
            MODELS_DIR,
            prep_bundle["feature_columns"],
        )

    st.session_state["prep_bundle"] = prep_bundle
    st.session_state["trained_models"] = trained_models
    st.session_state["leaderboard"] = leaderboard

    st.session_state["active_model"] = str(
        leaderboard.iloc[0]["Model"]
    )

    st.session_state.pop("ensemble_df", None)
    st.session_state.pop("last_tuning_result", None)


# --------------------------------------------------
# RESET DATASET
# --------------------------------------------------

def reset_default_dataset() -> None:

    df = save_default_dataset(DATASET_PATH)

    st.session_state["raw_df"] = df
    st.session_state["custom_features"] = {}
    st.session_state["prep_config"] = PreprocessingConfig()

    retrain_pipeline(persist_pkls=True)


# --------------------------------------------------
# SESSION INITIALIZATION
# --------------------------------------------------

def initialize_session_state() -> None:

    if "raw_df" not in st.session_state:
        st.session_state["raw_df"] = cached_load_dataset(
            str(DATASET_PATH)
        )

    if "prep_config" not in st.session_state:
        st.session_state["prep_config"] = PreprocessingConfig()

    if "custom_features" not in st.session_state:
        st.session_state["custom_features"] = {}

    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = (
            _seed_initial_history()
        )

    if "studio_open" not in st.session_state:
        st.session_state["studio_open"] = False

    if (
        "prep_bundle" not in st.session_state
        or "trained_models" not in st.session_state
    ):

        df = st.session_state["raw_df"]
        cfg = st.session_state["prep_config"]

        sig = f"{len(df)}_{list(df.columns)}_{cfg.to_dict()}"

        with st.spinner(
            "Bootstrapping PropVal AI workbench & training initial ML models..."
        ):

            boot = cached_bootstrap_workbench(
                sig,
                df,
                cfg.to_dict(),
            )

        st.session_state["prep_bundle"] = boot["prep_bundle"]
        st.session_state["trained_models"] = boot["trained_models"]
        st.session_state["leaderboard"] = boot["leaderboard"]

        st.session_state["active_model"] = str(
            boot["leaderboard"].iloc[0]["Model"]
        )


# --------------------------------------------------
# MAIN DASHBOARD
# --------------------------------------------------

def main() -> None:

    inject_executive_css()

    initialize_session_state()

    active_model = st.session_state["active_model"]
    prep_bundle = st.session_state["prep_bundle"]

    selected_module = render_sidebar_navigation(
        active_model=active_model,
        n_records=len(prep_bundle["cleaned_df"]),
        n_features=len(prep_bundle["feature_columns"]),
    )

    if st.session_state.get("studio_open", False):

        render_live_data_feature_studio(
            retrain_fn=retrain_pipeline,
            reset_fn=reset_default_dataset,
        )

    module_router = {
        "1. Home Dashboard": render_home_dashboard,
        "2. Dataset Explorer": lambda: render_dataset_explorer(
            retrain_pipeline
        ),
        "3. Data Preprocessing": lambda: render_data_preprocessing(
            retrain_pipeline
        ),
        "4. Exploratory Data Analysis": render_eda_suite,
        "5. Price Prediction": render_price_prediction,
        "6. ML Model Comparison": render_model_comparison,
        "7. Model Evaluation": render_model_evaluation,
        "8. Clustering & PCA": render_clustering_pca,
        "9. Hyperparameter Tuning": render_hyperparameter_tuning,
        "10. Ensemble Learning": render_ensemble_learning,
        "11. Explainable AI": render_explainable_ai,
        "12. AI Ethics & Fairness": render_ai_ethics_fairness,
        "13. ML Practical Laboratory": render_ml_practical_lab,
        "14. Reports & History": render_reports_history,
        "15. About Project": render_about_project,
    }

    handler = module_router.get(
        selected_module,
        render_home_dashboard,
    )

    handler()


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
