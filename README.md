# Intelligent Customer Churn Prediction & Risk Analysis System

An end-to-end machine learning project that predicts which subscription customers are likely to cancel, explains why, and tells the retention team **whom to contact first and what to do**.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/status-complete-2ea44f)
![Data](https://img.shields.io/badge/data-synthetic-lightgrey)

> **Lifecycle:** Data → Cleaning → EDA → Feature Engineering → Model → Evaluation → Prediction → Business Decision

---

## Table of Contents

1. [Overview](#overview)
2. [Key Results](#key-results)
3. [Features](#features)
4. [Architecture](#architecture)
5. [Project Structure](#project-structure)
6. [Getting Started](#getting-started)
7. [Usage](#usage)
8. [Methodology](#methodology)
9. [Configuration](#configuration)
10. [Outputs](#outputs)
11. [Limitations](#limitations)
12. [Future Work](#future-work)
13. [Author](#author)

---

## Overview

A subscription company wants to answer six questions:

- Which customers are likely to leave?
- What customer behaviour indicates churn?
- Which segments carry the highest risk?
- What factors influence churn?
- Can customers be identified *before* they leave?
- Which customers should the retention team contact first?

This project answers them with a reproducible pipeline: it cleans messy customer records, explores churn drivers, engineers features, compares four classification models against a baseline, converts the best model's output into **calibrated churn probabilities**, and turns those into **risk levels, retention priorities and recommended actions** for every customer. A Streamlit app exposes the results as a dashboard and a single-customer prediction form.

> **Note:** the dataset is **synthetic** (10,000 customers, 18 fields, seeded for reproducibility). Findings demonstrate the method and describe simulated behaviour, not a real business.

---

## Key Results

Evaluated on a held-out test set of 10,000 customers (15.8% churn), default 0.5 cut-off:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (everyone stays) | 0.842 | 0.000 | 0.000 | 0.000 | 0.500 |
| **Logistic Regression** (selected) | 0.696 | 0.304 | 0.710 | 0.425 | **0.763** |
| Decision Tree | 0.640 | 0.261 | 0.694 | 0.379 | 0.711 |
| Random Forest | 0.760 | 0.345 | 0.574 | 0.431 | 0.751 |
| KNN | 0.846 |	0.655 |	0.060 |	0.110 |	0.713 |

**Why accuracy is not the goal:** the "everyone stays" baseline is 84.2% accurate yet finds no churners. Models were chosen by a business rule: among those that catch at least 60% of churners, take the best ROC-AUC (quality of the risk ranking).

**Risk scoring (out-of-fold, calibrated probabilities):**

| Risk level | Probability | Customers | Actual churn rate |
|---|---|---|---|
| Low | below 30% | 8,575 | 11% |
| Medium | 30% to below 70% | 1,372 | 42% |
| High | 70% and above | 53 | 79% |

- Predicted and actual churn agree inside each band, so the thresholds are meaningful.
- Contacting the Medium + High group (15% of customers) reaches about **42% of all churners**; the top 10% by probability reaches about 31%.
- 22 customers are **Priority 1** (high churn risk and high revenue at risk).

**Strongest churn drivers** (permutation importance and Random Forest agree): contract type, tenure, customer satisfaction, engagement score, support risk.

---

## Features

- **Data cleaning** of a deliberately messy file: placeholders, impossible values, wrong types, inconsistent labels, duplicates.
- **Exploratory analysis** answering one business question per chart.
- **Rule-based risk groups** built before any ML, for a transparent baseline.
- **Feature engineering:** Customer Lifetime Value, Engagement Score, Support Risk, Inactivity Flag, Annual Revenue at Risk.
- **Leakage-safe modelling:** split first; encoders and scalers live inside Scikit-learn pipelines.
- **Four models plus a baseline**, with cross-validation and business-driven selection.
- **Probability calibration** so a score of 0.30 means roughly 30% churn.
- **Retention priority framework** combining risk and customer value.
- **Recommendation engine** mapping each customer's main issue to an action.
- **Reusable `predict_customer()` function**, saved model artifacts (joblib) and a **Streamlit app**.
- **Configurable thresholds**: nothing is hard-coded outside `src/config.py`.

---

## Architecture

<!--
```mermaid
flowchart LR
    A[1. Data<br/>raw CSV] -> B[2. Cleaning]
    B -> C[3. EDA]
    C -> D[4. Feature Engineering<br/>rules, features, encoding, scaling]
    D -> E[5. Model<br/>split, train 4 models]
    E -> F[6. Evaluation<br/>metrics, importance]
    F -> G[7. Prediction<br/>probability, risk, priority]
    G -> H[8. Business Decision<br/>actions, report, app]
```-->

<!-- Optional: add the exported diagram -->
![Architecture](docs/project_pipeline_diagram.png)

---

## Project Structure

```
customer-churn-ml/
├── data/
│   ├── raw/                     # messy input data
│   └── processed/               # cleaned and feature-engineered data
├── notebooks/
│   └── churn_analysis.ipynb     # step-by-step walkthrough
├── src/
│   ├── config.py                # all thresholds, feature lists, paths
│   ├── data_loader.py
│   ├── preprocessing.py         # cleaning, encoding, scaling
│   ├── feature_engineering.py   # warning signals and engineered features
│   ├── model_training.py        # split, models, calibration, saving
│   ├── evaluation.py            # metrics, selection, importance, charts, PDF
│   ├── prediction.py            # reusable predict_customer()
│   └── recommendation.py        # key risk factor, actions, priority
├── models/
│   ├── churn_model.pkl
│   ├── preprocessing.pkl
│   └── metadata.json
├── reports/
│   ├── customer_risk_report.csv
│   ├── model_comparison.csv
│   ├── model_report.pdf
│   └── figures/
├── run_pipeline.py              # runs everything end to end
├── app.py                       # Streamlit interface
├── requirements.txt
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.9 or newer
- pip

### Installation

```bash
git clone https://github.com/Pratik5767/Intelligent-Customer-Churn-Prediction-And-Retention-Risk-Analysis-System.git
cd Intelligent-Customer-Churn-Prediction-And-Retention-Risk-Analysis-System

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### Run the full pipeline

```bash
python run_pipeline.py
```

This cleans the data, builds features, trains and evaluates the models, scores every customer, and writes the risk report, figures, PDF report and saved model. It takes about 10 seconds.

### Open the notebook

```bash
jupyter notebook notebooks/generate_dataset.ipynb
jupyter notebook notebooks/intelligent_customer_churn.ipynb
jupyter notebook notebooks/eda.ipynb
```

### Launch the app

```bash
streamlit run app.py
```

> Run `python run_pipeline.py` first so the saved model and risk report exist.

---

## Usage

### Predict a single customer

```python
from src.prediction import predict_customer

result = predict_customer({
    "Customer_ID": "C1025",
    "Tenure_Months": 4,
    "Monthly_Charges": 999,
    "Contract_Type": "Month-to-Month",
    "Support_Tickets": 5,
    "Complaints": 3,
    "Usage_Hours": 6,
    "Customer_Satisfaction": 2,
    "Last_Login_Days": 40,
})
print(result)
```

Example output:

```text
{'Customer_ID': 'C1025', 'Churn_Probability': 0.9296, 'Risk_Level': 'HIGH',
 'Customer_Value': 'High', 'Retention_Priority': 'Priority 1',
 'Key_Risk_Factor': 'Complaints / support issues',
 'Recommended_Action': 'Retention team contact - Customer support intervention'}
```

Any fields you omit fall back to the typical (median or most frequent) training value.

### Use the saved model directly

```python
import joblib

prep  = joblib.load("models/preprocessing.pkl")
model = joblib.load("models/churn_model.pkl")
probability = model.predict_proba(prep.transform(customers[features]))[:, 1]
```

### Streamlit app

- **Dashboard:** total customers, predicted churn customers, high- and medium-risk counts, average churn probability, priority charts and a filterable contact-first table with CSV download.
- **Predict a customer:** enter tenure, charges, contract, tickets, usage, satisfaction, last login and complaints to get probability, risk level, priority, main risk factor and recommended action.

<!-- Optional screenshots -->
<!-- ![Dashboard](docs/images/streamlit_dashboard.png) -->
<!-- ![Prediction](docs/images/streamlit_prediction.png) -->

---

## Methodology

### 1. Data understanding and cleaning
The raw file has 10,070 rows and 18 fields with missing values in 15 columns, hidden placeholders (`?`, `Unknown`, `-1`), impossible values (for example age 999), numbers stored as text, inconsistent labels and 70 duplicate rows. The cleaning function standardises text, fixes types, marks out-of-range values as missing, removes duplicates **before** imputing, then fills gaps with the median (numeric), mode (categories, satisfaction), plan-based median (Monthly_Charges) and `Monthly × Tenure × 0.96` (Total_Charges). Result: 10,000 clean rows.

### 2. Exploratory analysis (churn rate)

| Driver | Finding |
|---|---|
| Contract type | Month-to-Month 22%, One Year 10%, Two Year 4% |
| Tenure | 25% in the first 6 months, 9% after 37+ months |
| Satisfaction | Score 2: 37%, score 5: 7% |
| Complaints | 0: 11%, 2: 26%, 3+: 37% |
| Support tickets | 0: 11%, 5+: 33% |
| Logins per month | 0–5: 30%, 21+: 11% |
| Subscription | Premium 19%, Basic 14% |
| Location | Weak driver (14% to 18%) |

### 3. Rule-based behaviour groups
Five warning signals (low usage, high complaints, high tickets, low satisfaction, recent inactivity) give transparent High (3+), Medium (1–2) and Low (0) groups. Churn rises from 9% with no signals to 52% with four.

### 4. Feature engineering

| Feature | Definition |
|---|---|
| `Customer_Lifetime_Value` | Monthly_Charges × Tenure_Months |
| `Engagement_Score` | Weighted logins, usage and recency (0–100), using fixed caps |
| `Support_Risk` | Support_Tickets + 2 × Complaints |
| `Inactivity_Flag` | 1 if Last_Login_Days > 14 |
| `Annual_Revenue_At_Risk` | Monthly_Charges × 12 (retention value, not a model input) |

`Total_Charges` is excluded from the model because it is mostly Monthly × Tenure, already captured by Customer Lifetime Value.

### 5. Encoding and scaling
Ordinal encoding for ordered categories (Contract_Type, Subscription_Type); one-hot encoding for Gender, Location and Payment_Method. StandardScaler is applied for Logistic Regression and KNN, and skipped for tree models. Everything is fitted on training data only.

### 6. Modelling and evaluation
80/20 stratified split (random state 42). Logistic Regression, Decision Tree, Random Forest and KNN are compared against an "everyone stays" baseline using accuracy, precision, recall, F1, confusion matrices and ROC-AUC, plus five-fold cross-validation on the training set.

### 7. Calibrated risk scoring
Balanced class weights inflate probabilities, so the selected model is wrapped in sigmoid calibration. Every customer is scored **out-of-fold** (by a model that never saw them), and the final model is then refitted on all data for deployment.

### 8. Retention priority

| Priority | Rule |
|---|---|
| Priority 1 | High risk + high customer value |
| Priority 2 | High risk + medium customer value |
| Priority 3 | Medium risk + high customer value |
| Priority 4 | High risk + low value, or Medium risk + medium value |
| Priority 5 | Medium risk + low value |
| No action | Low risk |

Customer value is the tier (bottom, middle, top third) of **annual revenue at risk**. A backward-looking measure (Monthly × Tenure) was rejected because new customers churn most yet look low-value on it.

### 9. Recommendation engine
Rules are checked in order; the first match is the key risk factor.

| Condition | Recommended action |
|---|---|
| 2+ complaints or 3+ tickets | Customer support intervention |
| Satisfaction 2 or lower | Satisfaction recovery call |
| More than 14 days since last login | Re-engagement campaign |
| Usage below 12 hours | Engagement campaign |
| Monthly charges of 850 or more | Pricing / discount review |
| Month-to-month contract | Contract upgrade offer |

High-risk customers additionally get "Retention team contact".

---

## Configuration

All tunable values live in [`src/config.py`](src/config.py). Edit the file, then rerun `python run_pipeline.py`.

| Setting | Default | Purpose |
|---|---|---|
| `RISK_LOW_MAX` / `RISK_HIGH_MIN` | 0.30 / 0.70 | Risk level cut-offs on churn probability |
| `VALUE_COLUMN` | `Annual_Revenue_At_Risk` | Basis of value tiers |
| `VALUE_LOW_QUANTILE` / `VALUE_HIGH_QUANTILE` | 0.33 / 0.67 | Value tier cut-offs |
| `INACTIVITY_DAYS` | 14 | Inactivity flag and signal |
| `LOW_USAGE_HOURS` | 12 | Low-usage signal |
| `HIGH_COMPLAINTS` / `HIGH_TICKETS` | 2 / 3 | Complaint and ticket signals |
| `LOW_SATISFACTION` | 2 | Low-satisfaction signal |
| `HIGH_CHARGES` | 850 | High-charges recommendation |
| `RULE_HIGH_MIN_SIGNALS` | 3 | Rule-based High group |
| `MIN_RECALL_FOR_SELECTION` | 0.60 | Model selection rule |
| `RANDOM_STATE` / `TEST_SIZE` | 42 / 0.20 | Reproducible split |

> **Tip:** with the default 0.70 cut-off only 45 customers are High risk. Lowering `RISK_HIGH_MIN` to 0.50 gives about 200 customers with roughly 60% actual churn. Choose the cut-off according to how many customers your retention team can contact.

---

## Outputs

| File | Description |
|---|---|
| `reports/customer_risk_report.csv` | Per-customer probability, risk level, value, key risk factor, priority and recommended action, sorted by priority |
| `reports/model_comparison.csv` | Metrics for every model |
| `reports/model_report.pdf` | Summary report with comparison, ROC, confusion matrices, importance and risk overview |
| `reports/figures/` | ROC curves, confusion matrices, feature importance, risk overview |
| `models/churn_model.pkl` | Calibrated classifier |
| `models/preprocessing.pkl` | Fitted encoder and scaler |
| `models/metadata.json` | Model name, features, defaults, value cut-offs, test metrics |

---

## Limitations

- **Synthetic data.** Results describe simulated patterns; rerun on real data before drawing business conclusions.
- **Moderate predictive power** (ROC-AUC ≈ 0.76) and **low precision** (≈ 31% at the default cut-off): churn contains substantial randomness, so use the ranked list, not a yes/no verdict.
- **Imputation statistics** were computed on the full dataset before the split, a small, accepted simplification.
- **KNN** is judged at the default 0.5 cut-off; its low recall reflects the cut-off on imbalanced data rather than the algorithm alone.
- **Association, not causation:** drivers show what moves with churn, not what causes it.
- No SQL layer and no extensive hyper-parameter search yet.

---

## Future Work

- Retrain and recalibrate on real customer data.
- Hyper-parameter tuning and threshold optimisation against a cost model (cost of a call vs. value of a saved customer).
- Add gradient boosting and compare.
- Store customers and scores in SQLite or MySQL.
- Monitor calibration and drift over time; schedule retraining.
- Add automated tests and CI.

---

## Author

**Pratik Vishwas Salunkhe** — AI/ML Developer Intern
[GitHub](https://github.com/Pratik5767) · [LinkedIn](https://www.linkedin.com/in/pratik-salunkhe-84157a269/)
