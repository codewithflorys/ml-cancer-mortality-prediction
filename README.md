# Cancer Mortality Prediction using an Adaptive Machine Learning Pipeline

![Python](https://img.shields.io/badge/Python-3.10-blue)
![ML](https://img.shields.io/badge/ML-Scikit--Learn-orange)
![Explainability](https://img.shields.io/badge/Explainability-SHAP-purple)
![API](https://img.shields.io/badge/API-FastAPI-green)
![Status](https://img.shields.io/badge/Status-Research-darkgreen)

---

## Key Highlights

* End-to-end modular machine learning pipeline
* Explainability using SHAP (Shapley Additive Explanations)
* Ablation study for feature impact analysis
* Uncertainty estimation via ensemble variance
* API deployment using FastAPI
* Research-oriented methodology and evaluation

---

## Problem Statement

Cancer mortality is influenced by a complex interplay of socio-economic, demographic, and healthcare-related factors. While predictive modeling can provide useful estimates, understanding how much these variables explain mortality remains an open challenge.

Real-world datasets are heterogeneous, incomplete, and non-standardized, making it difficult to design models that generalize effectively.

This project investigates how well socio-economic variables alone can explain cancer mortality while proposing a robust and adaptive machine learning pipeline.

---

## Data Source

Dataset: https://data.world/exercises/linear-regression-exercise-1

The dataset aggregates data from:

* U.S. Census Bureau
* ClinicalTrials.gov
* National Cancer Institute

It includes socio-economic, demographic, and health-related features at the county level.

---

## Data & Model Availability

The dataset and generated artifacts are **not included** in this repository.

The following files are intentionally excluded:

* data/raw/cancer_regression.csv
* data/processed/test_data.csv
* models/model.pkl
* reports/predictions.csv

### Why?

These files are excluded to ensure:

* Reproducibility of the pipeline
* Lightweight repository size
* Compliance with best practices in machine learning projects

### How to use

1. Download the dataset from:
   https://data.world/exercises/linear-regression-exercise-1

2. Place it in:
   data/raw/

3. Run the pipeline to regenerate:

   * processed data
   * trained models
   * predictions

---

## Objectives

* Build a reusable and modular ML pipeline
* Handle heterogeneous tabular data automatically
* Compare linear and non-linear models
* Evaluate performance using statistical metrics
* Provide model interpretability using SHAP
* Estimate predictive uncertainty

---

## Methodology

The problem is formulated as a regression task:

y = f(X) + ε

Where:

* y → cancer mortality rate
* X → socio-economic and demographic features

Objective:

minimize (1/n) Σ (yᵢ - f(xᵢ))²

---

### Pipeline Design

* Data preprocessing (handling missing values)

* Feature engineering

* ColumnTransformer (scaling + encoding)

* Model training:

  * Linear Regression
  * Random Forest
  * Gradient Boosting
  * XGBoost

* Model selection using R², RMSE, and MAE

---

## Results

Best model performance:

* R² ≈ 0.63
* RMSE ≈ 17.34
* MAE ≈ 12.44

These results show that socio-economic variables explain a meaningful portion of mortality variability, but not completely.

---

## Ablation Study

* Raw features → R² = 0.59
* With feature engineering → R² = 0.63

Feature engineering improves performance, but gains remain moderate.

---

## Error Analysis

Prediction errors are unevenly distributed across samples.

Higher errors occur in regions with complex feature interactions, indicating model limitations and missing variables (e.g., clinical or environmental factors).

---

## Interpretability (SHAP)

SHAP explains predictions as:

f(x) = φ₀ + Σ φᵢ

This enables:

* Global feature importance
* Local prediction explanations
* Identification of key drivers

---

## Uncertainty Estimation

Prediction uncertainty is estimated using ensemble variance:

σ²(x) = Var(fₜ(x))

Higher variance indicates lower confidence in predictions.

---

## Project Structure

```
ml-cancer-mortality-prediction/
│
├── config/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── input/
│
├── models/
│
├── notebooks/
│   └── cancer_mortality_prediction_pipeline.ipynb
│
├── reports/
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   ├── shap_analysis.py
│   ├── error_analysis.py
│   ├── ablation_study.py
│   ├── api.py
│   └── client.py
│
├── requirements.txt
└── README.md
```

---

## Notebook

The project includes:

notebooks/cancer_mortality_prediction_pipeline.ipynb

It provides:

* Exploratory Data Analysis (EDA)
* Model training and evaluation
* SHAP-based interpretability
* Uncertainty estimation

---

## How to Run

### Install dependencies

pip install -r requirements.txt

---

### Training

python -m src.train

---

### Evaluation

python -m src.evaluate

---

### Ablation Study

python -m src.ablation_study

---

### Error Analysis

python -m src.error_analysis

---

### Prediction from CSV

Create:

data/input/test_input.csv

Run:

python -m src.predict --input data/input/test_input.csv

Output:

reports/predictions.csv

---

## API

python -m uvicorn src.api:app --reload

Open:

http://127.0.0.1:8000/docs

---

### Example API Input

```json
{
"avganncount": 200,
"avgdeathsperyear": 150,
"incidencerate": 450,
"medincome": 50000,
"popest2015": 100000,
"povertypercent": 12,
"studypercap": 200,
"binnedinc": "(45000, 48000]",
"medianage": 38,
"medianagemale": 37,
"medianagefemale": 39,
"geography": "SomeCounty",
"percentmarried": 0.5,
"pctnohs18_24": 10,
"pcths18_24": 40,
"pctsomecol18_24": 30,
"pctbachdeg18_24": 20,
"pcths25_over": 80,
"pctbachdeg25_over": 30,
"pctemployed16_over": 60,
"pctunemployed16_over": 5,
"pctprivatecoverage": 70,
"pctprivatecoveragealone": 50,
"pctempprivcoverage": 60,
"pctpubliccoverage": 30,
"pctpubliccoveragealone": 20,
"pctwhite": 80,
"pctblack": 10,
"pctasian": 5,
"pctotherrace": 5,
"pctmarriedhouseholds": 60,
"birthrate": 12
}
...
```

---

## Client

python -m src.client

---

## Future Work

* Integration of clinical datasets
* Deep learning approaches
* Docker deployment
* Experiment tracking with MLflow

---

## Conclusion

Socio-economic variables partially explain cancer mortality patterns but are insufficient to capture the full complexity of the phenomenon.

This project demonstrates a robust and adaptive machine learning pipeline while highlighting the limitations of purely data-driven approaches in public health modeling.

Future improvements require richer datasets and more advanced modeling techniques.
