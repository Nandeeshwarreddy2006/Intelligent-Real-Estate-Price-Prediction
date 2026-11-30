# PowerPoint Presentation Guide (`Project_Presentation.pptx`)

A ready-to-present **14-slide PowerPoint deck** has been generated at `docs/Project_Presentation.pptx`. Below is the slide-by-slide walkthrough and suggested speaker notes + screenshots to insert during your final presentation.

| Slide # | Title | Visuals to Show / Insert | Key Speaker Talking Points |
|---:|---|---|---|
| **1** | **Title Slide — PropVal AI** | Project logo / `screenshots/dashboard.png` thumbnail | Introduce the Intelligent Real Estate Price Prediction & ML Workbench (16 modules, Executive PropTech stack). |
| **2** | **Problem Statement & Objectives** | Real estate appraisal vs AI AVM comparison | Explain why manual valuations fail at scale and state your 3 core objectives (AVM accuracy, full ML transparency, live retraining). |
| **3** | **System Architecture** | Architecture flowchart (UI → Preprocessing → Models → XAI → Studio) | Walk through the modular `src/` layout (`preprocessing.py`, `train_model.py`, `evaluation.py`, `prediction.py`, `xai_ethics.py`). |
| **4** | **Dataset & Explorer (Module 2)** | Screenshot of Dataset Explorer + `df.describe()` | Highlight 1,500+ residential listings across 8 Indian cities, 19 columns, CSV upload, and interactive filtering. |
| **5** | **Data Preprocessing (Module 3)** | Before/After Boxplot screenshot | Show how 166 missing cells, 18 duplicates, and 269 outliers are cleaned inside leakage-free `ColumnTransformer` pipelines. |
| **6** | **Exploratory Data Analysis (Module 4)** | Price KDE + Correlation Heatmap + OLS Scatter | Explain key market drivers: `Area_SqFt` positive correlation and `Distance_Metro_km` transit discount. |
| **7** | **Live Price Prediction Studio (Module 5)** | Screenshot of Gauge + 5-Yr Forecast | Demo changing Area/BHK/Metro sliders to show instant INR valuation, 90% confidence gauge, and 5-year CAGR curves. |
| **8** | **Model Comparison & Evaluation (Modules 6 & 7)** | Leaderboard + Actual vs Predicted + Q-Q Plot | Highlight XGBoost champion (**R² = 0.9676, RMSE = ₹32.50 L**) and 5-fold CV stability (**0.9407 ± 0.0194**). |
| **9** | **Clustering & PCA (Module 8)** | Elbow Curve + 3D PCA Scatter | Show K-Means segmentation into Budget, Mid-Segment, Luxury, and Ultra-Luxury tiers. |
| **10** | **Tuning & Ensemble Learning (Modules 9 & 10)** | GridSearchCV lift + Stacking bar chart | Show how Stacking (**R² = 0.9401**) and GridSearchCV outperform single Decision Tree (**0.8301**). |
| **11** | **Explainable AI — SHAP (Module 11)** | SHAP Waterfall screenshot | Explain *why* a specific house received its price (positive vs. negative ₹ Lakh attributions). |
| **12** | **AI Ethics, Fairness & ML Lab (Modules 12 & 13)** | Regional MAPE parity + ROC Curve (AUC 0.8405) | Discuss subgroup error parity, zero PII leakage, security risk controls, and classification/clustering syllabus labs. |
| **13** | **Live Data Studio & Reports (Modules 14 & 16)** | Live Studio grid + Exported HTML/PDF Report | Demo adding a new property or custom feature (e.g., `EV_Charging`) and watching models retrain automatically. |
| **14** | **Conclusion & Future Scope** | Live Streamlit URL / GitHub QR code | Summarize results, deployment readiness, and future roadmap (Mapbox geospatial heatmaps & RERA API feeds). |
