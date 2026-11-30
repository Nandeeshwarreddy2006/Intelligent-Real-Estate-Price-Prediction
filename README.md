# 🏡 PropVal AI – Intelligent Real Estate Price Prediction

### Machine Learning-Based Property Price Prediction System

<p align="center">
  <a href="https://enhamyggkm5appcvf9eyx62.streamlit.app/">
    <strong>🚀 LIVE DASHBOARD – TRY PROPVAL AI</strong>
  </a>
</p>

**GitHub Repository:** [Intelligent Real Estate Price Prediction](https://github.com/Nandeeshwarreddy2006/Intelligent-Real-Estate-Price-Prediction)

---

## 📌 Project Overview

Intelligent Real Estate Price Prediction is a Machine Learning project designed to predict residential property prices based on various property features such as location, area, number of bedrooms, bathrooms, property condition, and other important characteristics.

The project uses multiple Machine Learning algorithms to analyze historical real estate data, identify important features, and generate estimated property prices.

An interactive dashboard built using Python and Streamlit allows users to enter property details, explore data visualizations, compare ML models, and obtain price predictions.

## 🎯 Objectives

- Develop an intelligent property price prediction system.
- Apply data preprocessing techniques to real-world datasets.
- Implement and compare different Machine Learning algorithms.
- Evaluate model performance using standard regression metrics.
- Perform data visualization and exploratory data analysis.
- Build an interactive dashboard for real estate price prediction.
- Understand fairness, bias, privacy, and ethical implications of Machine Learning.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning algorithms |
| Streamlit | Interactive dashboard |
| Joblib | Model saving and loading |
| Plotly | Interactive visualizations |
| Git & GitHub | Version control |

## 📊 Dataset

**Dataset:** Residential Housing Dataset (`housing.csv`)

The dataset contains residential property information and property prices.

Important features include:

- Property quality
- Living area (square feet)
- Number of bedrooms
- Number of bathrooms
- Garage capacity
- Year built
- Neighborhood
- Property condition
- Sale price (target variable)

## 🧠 Machine Learning Algorithms

### Supervised Learning
- Linear Regression
- Decision Tree Regression
- Random Forest Regression
- Support Vector Regression (SVR)
- K-Nearest Neighbors Regression

### Unsupervised Learning
- K-Means Clustering
- Principal Component Analysis (PCA)
- Anomaly Detection

### Model Optimization
- GridSearchCV
- RandomizedSearchCV
- K-Fold Cross Validation
- Hyperparameter Tuning

## 🧹 Data Preprocessing

The project applies the following preprocessing techniques:

- Handling missing values
- Removing duplicate records
- Outlier detection and treatment
- One-Hot Encoding
- Label Encoding where appropriate
- Feature Scaling
- Normalization and Standardization
- Train-Test Splitting

## 📈 Model Evaluation

Machine Learning models are evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-Squared (R²) Score

The models are compared to identify suitable algorithms for property price prediction.

## 📊 Dashboard Features

The interactive dashboard includes:

1. **Home Dashboard** – Dataset overview and important statistics.
2. **Price Prediction** – Predict estimated property prices using user inputs.
3. **Model Comparison** – Compare different Machine Learning algorithms.
4. **Model Evaluation** – Display MAE, MSE, RMSE, and R² scores.
5. **Data Analytics** – Explore price distributions, correlations, and feature importance.
6. **ML Insights & Ethics** – Understand model fairness, bias, and privacy considerations.

## 🌐 Live Application

The PropVal AI application is deployed using Streamlit Community Cloud.

**[Click here to open the live dashboard](https://enhamyggkm5appcvf9eyx62.streamlit.app/)**

## 📂 Project Structure

```text
Intelligent-Real-Estate-Price-Prediction/
│
├── app.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── evaluation.py
│   ├── pages_modeling.py
│   ├── pages_overview.py
│   ├── pages_trust_lab.py
│   ├── prediction.py
│   ├── preprocessing.py
│   ├── report_generator.py
│   ├── studio_panel.py
│   ├── train_model.py
│   ├── ui_components.py
│   └── xai_ethics.py
│
├── dataset/
│   └── housing.csv
│
├── models/
│   ├── decision_tree.pkl
│   ├── linear_regression.pkl
│   ├── random_forest.pkl
│   └── model_metadata.json
│
├── notebooks/
│   └── model_experiments.ipynb
│
├── screenshots/
│   └── dashboard.png
│
└── docs/
    ├── PPT_Content_Guide.md
    ├── Project_Report.html
    ├── Project_Report.md
    └── PropVal_AI_Presentation.pptx
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Nandeeshwarreddy2006/Intelligent-Real-Estate-Price-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd Intelligent-Real-Estate-Price-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## 🎓 Academic Relevance

This project applies concepts covered in the Machine Learning course (2026–27).

| Unit | Concepts Implemented |
|---|---|
| Unit I | Data Preprocessing |
| Unit II | Supervised Learning |
| Unit III | Unsupervised Learning |
| Unit IV | Model Evaluation and Selection |
| Unit V | Practical ML Implementation and Hyperparameter Tuning |
| Unit VI | Ethical and Social Implications of ML |

### Course Outcomes

- **CO4:** Evaluate the performance of Machine Learning algorithms using validation techniques.
- **CO5:** Develop a Machine Learning project using Scikit-learn and real-world datasets.
- **CO6:** Analyze the ethical and social implications of ML.

## 🔐 Ethical Considerations

- Analyze potential bias in property price predictions.
- Avoid unfair discrimination based on sensitive characteristics.
- Protect user-provided property information.
- Clearly communicate that predictions are estimates, not guaranteed market prices.
- Consider secure deployment and responsible data usage.

## 🚀 Future Enhancements

- Integration of real-time property listings.
- Location-based property price analysis.
- Interactive maps for property visualization.
- Advanced ensemble learning techniques.
- Explainable AI for prediction transparency.
- Improved cloud deployment and scalability.

## 👨‍💻 Author

**Nandeeshwar Reddy**

B.Tech – Computer Science and Engineering  
Specialization: Data Science and Data Engineering

- **GitHub:** [Nandeeshwarreddy2006](https://github.com/Nandeeshwarreddy2006)
- **Project Repository:** [Intelligent Real Estate Price Prediction](https://github.com/Nandeeshwarreddy2006/Intelligent-Real-Estate-Price-Prediction)
- **Live Dashboard:** [PropVal AI](https://enhamyggkm5appcvf9eyx62.streamlit.app/)

---

⭐ If you find this project interesting, consider giving the repository a star!

**Note:** This project is developed for academic and educational purposes as part of the Machine Learning course, Session 2026–27.
