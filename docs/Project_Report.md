# Intelligent Real Estate Price Prediction & Machine Learning Workbench (PropVal AI)

**Complete Academic & Technical Project Report**

---

## Abstract

Accurate residential property valuation is critical for homebuyers, mortgage lenders, real estate developers, and urban planners. Traditional manual appraisals suffer from subjectivity, geographic inconsistency, and slow turnaround times. **PropVal AI** is a modular, production-grade **Intelligent Real Estate Price Prediction & Machine Learning Workbench** built with **Python, Streamlit, Scikit-Learn, XGBoost, SHAP, and Plotly**. Designed with an Executive PropTech aesthetic, the platform integrates **16 end-to-end modules** spanning data exploration, configurable preprocessing, visual EDA, real-time property price prediction, 7-algorithm regression benchmarking, residual & cross-validation diagnostics, K-Means & 3D PCA segmentation, GridSearchCV/RandomizedSearchCV hyperparameter tuning, ensemble learning, SHAP explainable AI, fairness & privacy auditing, an ML practical syllabus laboratory, downloadable valuation reports, and a **Live Data & Feature Studio** that retrains models in real time when records or custom features are modified. On a 1,500-property multi-city Indian residential dataset, **XGBoost** achieved a holdout Test $R^2 = 0.9676$ (RMSE = ₹32.50 Lakhs, MAE = ₹22.16 Lakhs) and 5-fold cross-validation mean $R^2 = 0.9407 \pm 0.0194$.

---

## 1. Introduction & Problem Statement

Residential real estate pricing depends on complex, non-linear interactions between structural attributes (area, BHK, bathrooms, floor, property age), micro-location premiums (city, locality, metro proximity), and community amenities (swimming pool, gym, gated security, clubhouse). Linear heuristics fail to capture regional valuation multipliers and diminishing marginal returns.

### Core Objectives
1. **Automated Valuation Model (AVM):** Deliver instant property valuations in INR Lakhs/Crores with 90% confidence intervals, rate/sq.ft. city comparisons, and 5-year capital appreciation forecasts.
2. **Configurable & Leakage-Free ML Pipeline:** Encapsulate imputation, duplicate removal, outlier capping, encoding, and scaling inside scikit-learn `ColumnTransformer` pipelines.
3. **Comprehensive Model Benchmarking & Optimization:** Compare 7 regression models, execute K-Fold cross-validation, optimize hyperparameters via `GridSearchCV`/`RandomizedSearchCV`, and combine models via Bagging, Boosting, Voting, and Stacking ensembles.
4. **Trustworthy & Explainable AI:** Provide global feature importance, permutation importance, local SHAP waterfall explanations, regional fairness audits, and PII/security governance checks.
5. **Real-Time Adaptability (Module 16):** Allow users to add, edit, or delete property rows and engineer custom features live while automatically retraining models and refreshing all charts.

---

## 2. System Architecture & Technology Stack

| Layer | Technologies Used | Purpose |
|---|---|---|
| **Frontend & UI** | Streamlit, HTML5, CSS3, JavaScript (`components.html`), Plotly | Deep-slate sidebar, glassmorphic cards, animated count-up KPIs, interactive animated charts |
| **Data & Preprocessing** | Pandas, NumPy, SciPy, Scikit-Learn `ColumnTransformer` | Ingestion, Median/Mean/KNN imputation, IQR/Z-Score capping, One-Hot/Target encoding, scaling |
| **Machine Learning** | Scikit-Learn, XGBoost, Joblib | 7 regressors, 7 ensemble methods, K-Means, PCA, Logistic/RF classification, `.pkl` persistence |
| **Explainability & Audit** | SHAP (`TreeExplainer`, `LinearExplainer`, `KernelExplainer`) | Local waterfall feature attributions, permutation importance, subgroup MAPE disparity audits |
| **Notebooks & Docs** | Jupyter (`nbformat`), Matplotlib, Seaborn, OpenXML | Experiment reproducibility, visual verification, automated reporting |

---

## 3. Dataset Description & Preprocessing Pipeline

The built-in dataset (`dataset/housing.csv`) contains **1,518 raw records** (1,500 unique listings + 18 controlled duplicates, 166 missing cells, and injected anomalies for preprocessing demonstration) across **8 major Indian metro markets**: Mumbai, Bengaluru, Delhi NCR, Hyderabad, Pune, Chennai, Kolkata, and Ahmedabad.

### Key Features (19 Columns)
- **Identifiers & Target:** `Property_ID` (excluded from modeling), `Price_Lakhs` (target in INR Lakhs).
- **Location & Type:** `City`, `Locality`, `Property_Type` (`Apartment`, `Independent House`, `Villa`, `Penthouse`), `Furnishing_Status`.
- **Structural & Proximity:** `Area_SqFt`, `BHK`, `Bathrooms`, `Property_Age_Years`, `Distance_Metro_km`, `Floor_Number`, `Total_Floors`, `Parking_Slots`.
- **Amenities:** `Swimming_Pool`, `Gymnasium`, `Gated_Security`, `Power_Backup`, `Clubhouse` (plus dynamic custom features from Module 16).

### Preprocessing Execution Results (Default Configuration)
- **Missing Values Imputed:** `166` → `0` (Median/Mean/KNNImputer)
- **Duplicates Removed:** `18` rows (`1,518` → `1,500` clean records)
- **Outliers Capped:** `269` extreme values capped via IQR ($1.5 \times \text{IQR}$)
- **Train/Test Split:** 80% Train (`1,200` rows) / 20% Test (`300` rows)

---

## 4. Methodology & Implemented Modules (1–16)

1. **Home Dashboard:** Live pulsing status indicator, 4 animated JS count-up KPI cards, pipeline stepper, city-wise median/mean chart, and portfolio mix donut.
2. **Dataset Explorer:** CSV uploader with automatic fallback, multi-facet filters (City, BHK, Price Range, Search), health badges, and `df.describe()` profiling.
3. **Data Preprocessing:** Interactive builder for Imputation, Duplicate Removal, IQR/Z-Score Capping (with before/after boxplot shift), Encoding, Scaling, and Split ratio.
4. **Exploratory Data Analysis (EDA):** Price histogram + KDE density curve, correlation heatmap, scatter plots with OLS trendlines, city violin/box plots, and animated BHK trajectory.
5. **Price Prediction (Live Studio):** Real-time property configurator producing valuation, 90% confidence interval gauge, price/sq.ft. comparison badge, and 5-year appreciation projection.
6. **ML Model Comparison:** Live benchmark across 7 algorithms with `st.status` logs and grouped metric charts.
7. **Model Evaluation:** Actual vs. Predicted scatter, Residual histogram, Normal Q-Q plot, and K-Fold CV boxplots.
8. **Clustering & PCA:** K-Means Elbow & Silhouette analysis ($K=2..8$) paired with 2D & 3D PCA projections by market tier.
9. **Hyperparameter Tuning:** Interactive `GridSearchCV` and `RandomizedSearchCV` studio with baseline vs. tuned lift metrics and one-click model promotion.
10. **Ensemble Learning:** Comparative suite covering Single Decision Tree, Bagging, Random Forest, AdaBoost, Gradient Boosting, Voting, and Stacking Regressors.
11. **Explainable AI (XAI):** Global importance, Permutation importance ($\pm$ std), and interactive SHAP Waterfall explaining the exact Module 5 property.
12. **AI Ethics & Fairness:** Regional & price-bracket MAPE parity audit, PII column scanner, privacy checklist, and security risk matrix.
13. **ML Practical Laboratory:** Interactive syllabus experiments for Polynomial/Tree Regression, Binary Classification (Confusion Matrix & ROC-AUC), and K-Means vs. Agglomerative Clustering.
14. **Reports & History:** Session valuation log, comparison chart, and downloadable HTML (print-to-PDF) & CSV reports.
15. **About Project:** Objectives, end-to-end methodology diagram, tech stack, and Course Outcomes (CO1–CO5) mapping.
16. **Live Data & Feature Studio:** Quick-add property form, editable `st.data_editor` grid, and custom feature creator/remover with automatic live retraining.

---

## 5. Experimental Results

### 5.1 Regression Model Leaderboard (80/20 Split)

| Rank | Model | Test $R^2$ | Adjusted $R^2$ | RMSE (₹ Lakhs) | MAE (₹ Lakhs) | MAPE (%) | Train Time (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **XGBoost** | **0.9676** | **0.9581** | **32.50** | **22.16** | **11.13%** | 180.22 |
| 2 | Gradient Boosting | 0.9609 | 0.9494 | 35.73 | 25.01 | 12.18% | 410.07 |
| 3 | Random Forest | 0.9293 | 0.9084 | 48.04 | 32.29 | 16.40% | 228.50 |
| 4 | Linear Regression | 0.9049 | 0.8769 | 55.69 | 41.95 | 26.68% | 44.43 |
| 5 | Ridge Regression | 0.9047 | 0.8767 | 55.74 | 41.34 | 25.27% | 16.13 |
| 6 | Lasso Regression | 0.9046 | 0.8766 | 55.77 | 41.57 | 25.66% | 18.14 |
| 7 | Decision Tree | 0.8301 | 0.7801 | 74.44 | 48.46 | 23.87% | 20.62 |

### 5.2 Optimization, Ensemble & Validation Summary
- **5-Fold Cross-Validation (XGBoost):** Mean $R^2 = 0.9407 \pm 0.0194$.
- **Ensemble Learning Gains:** Stacking Regressor ($R^2 = 0.9401$, RMSE = ₹44.21 L) and Voting Regressor ($R^2 = 0.9326$) substantially reduced variance compared to the single Decision Tree baseline ($R^2 = 0.8301$).
- **Hyperparameter Tuning (Random Forest GridSearchCV):** Test $R^2$ improved from `0.9324` to `0.9336` (`max_depth=16, n_estimators=120`).
- **Practical Lab Classification (Affordable vs. Premium):** Random Forest Classifier achieved `77.6%` accuracy and `0.8405` ROC-AUC.
- **Clustering & PCA:** 3 principal components captured `48.22%` variance; $K=4$ Silhouette Score = `0.1387` across Budget, Mid-Segment, Luxury, and Ultra-Luxury clusters.
- **XAI & Fairness:** Local SHAP decomposed sample valuation from baseline ₹245.97 L to ₹242.56 L; cross-city MAPE disparity ratio measured `1.82x` with `0` PII columns exposed.

---

## 6. Conclusion & Future Scope

**PropVal AI** demonstrates how modern machine learning pipelines can be unified with interactive, transparent, and real-time web engineering. By combining automated preprocessing, gradient-boosted regression, SHAP explainability, fairness auditing, and a Live Data & Feature Studio, the system serves both as a practical PropTech valuation engine and a complete Machine Learning learning workbench.

### Future Enhancements
- Integration of interactive geospatial Folium/Mapbox heatmaps with latitude/longitude micro-neighborhood boundaries.
- Live ingestion of RERA property registration feeds and macroeconomic interest-rate indicators.
- Automated scheduled drift monitoring and cloud object-storage model registry versioning.
