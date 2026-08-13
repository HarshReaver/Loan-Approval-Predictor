# Loan Approval Prediction

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-F7931E?style=for-the-badge&logo=scikitlearn) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter)

A beginner-friendly machine learning project that predicts whether a loan application should be approved or rejected based on applicant information.

The notebook walks through the full workflow — loading data, cleaning it, training five different models, comparing their performance, and interpreting the results — so you can follow along step by step.

---

## Why this project matters

Banks receive thousands of loan applications but manually reviewing each one is slow and inconsistent. This project shows how machine learning can automate part of that decision using historical data, making the process faster and more objective.

---

## Dataset

This project uses the [Loan Prediction Problem] - https://www.analyticsvidhya.com/blog/2022/05/loan-prediction-problem-from-scratch-to-end/. Each row represents one loan applicant.

| Column            | Description                                   |
| ----------------- | --------------------------------------------- |
| Gender            | Applicant gender                              |
| Married           | Marital status                                |
| Dependents        | Number of dependents                          |
| Education         | Graduate or not graduate                      |
| Self_Employed     | Whether the applicant is self-employed        |
| ApplicantIncome   | Applicant's income                            |
| CoapplicantIncome | Co-applicant's income                         |
| LoanAmount        | Requested loan amount                         |
| Loan_Amount_Term  | Loan repayment term in months                 |
| Credit_History    | Credit history indicator (1 = good, 0 = poor) |
| Property_Area     | Urban / Semiurban / Rural                     |
| Loan_Status       | Target variable: approved or rejected         |

---

## How it works

```text
Raw loan data
   ↓
Clean missing values and convert text to numbers
   ↓
Split into training and testing sets
   ↓
Train 5 models (Decision Tree, KNN, SVM, Random Forest, XGBoost)
   ↓
Evaluate and compare performance
   ↓
Pick the best model and explain its decisions
```

The notebook explains each of these steps in detail with code and visualizations. See the [notebook](Loan_Approval_Predictor.ipynb) for the full walkthrough including data exploration charts, model training code, confusion matrices, and feature importance plots.

---

## Results

The models were evaluated using Accuracy, Precision, Recall, F1-Score, and ROC-AUC. Here are the results from one run:

| Model         | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| ------------- | -------: | --------: | -----: | -------: | ------: |
| SVM           |    0.854 |     0.832 |  0.988 |    0.903 |   0.795 |
| KNN           |    0.846 |     0.830 |  0.976 |    0.897 |   0.776 |
| Random Forest |    0.829 |     0.848 |  0.918 |    0.881 |   0.795 |
| Decision Tree |    0.821 |     0.825 |  0.941 |    0.879 |   0.726 |
| XGBoost       |    0.829 |     0.872 |  0.882 |    0.877 |   0.772 |

> **Note:** Exact scores may vary slightly between runs due to randomness in some models. The notebook contains detailed explanations of each metric, strengths and limitations of each model, and feature importance analysis.

---

## Which model should a bank actually use?

In our analysis, **SVM achieved the highest F1-Score (0.903)**, making it the best performer on raw metrics. However, picking a model for a real bank is not just about the highest score. There are two things to balance:

1. **Performance** — raw accuracy, precision, recall, and F1 scores.
2. **Explainability** — can the bank explain to a customer why their loan was rejected? This matters for trust and financial regulations.

How the models compare on this trade-off:

- **SVM / KNN** — scored the highest on metrics (SVM topped with 0.903 F1-Score), but act like a black box. Hard to explain individual decisions.
- **Decision Tree** — easiest to explain, but tends to overfit and is usually the least accurate.
- **Random Forest / XGBoost** — strong accuracy with the ability to show which features influenced the decision (feature importance).

> **Recommendation:** While **SVM** won on raw performance, **Random Forest** is the recommended choice for real-world bank deployment — its accuracy is very close to SVM while being fully explainable through feature importance. Banks need to justify their decisions to customers and regulators, which makes explainability essential. **XGBoost** is also worth considering if maximizing accuracy is the priority and explainability is handled separately.

> **Fairness note:** Before deploying any model, banks must also check for bias — for example, ensuring it doesn't unfairly reject people based on gender. This is beyond the scope of this project, but it is a critical real-world step.

---

## System architecture

How this model would fit into a real bank's loan approval pipeline:

```text
┌─────────────┐     ┌─────────────────┐    ┌───────────────┐
│ Loan Dataset│───> │ Data Preprocess │───>│ Train / Test  │
│   (Kaggle)  │     │                 │    │    80 / 20    │
└─────────────┘     └─────────────────┘    └───────┬───────┘
                                                   │
                ┌────────────┬───────────┬─────────┼──────────┐
                ▼            ▼           ▼         ▼          ▼
          ┌──────────┐ ┌──────────┐ ┌───────┐ ┌────────┐ ┌─────────┐
          │ Decision │ │   KNN    │ │  SVM  │ │Random  │ │ XGBoost │
          │   Tree   │ │          │ │       │ │ Forest │ │         │
          └────┬─────┘ └────┬─────┘ └───┬───┘ └───┬────┘ └────┬────┘
               └────────────┴───────────┴─────────┴───────────┘
                                      │
                                      ▼
                         ┌────────────────────────┐
                         │    Model Evaluation    │
                         │ Accuracy • Precision   │
                         │ Recall • F1 • ROC-AUC  │
                         └────────────┬───────────┘
                                      │
                              ┌───────┴───────┐
                              ▼               ▼
                       ┌────────────┐  ┌───────────────┐
                       │ Best Model │  │  Feature      │
                       │            │  │ Importance    │
                       └─────┬──────┘  │ Explainability│
                             │         └───────────────┘
                             ▼
                       ┌────────────┐
                       │   Loan     │
                       │ Prediction │
                       │ Approved / │
                       │  Rejected  │
                       └────────────┘
```

**In practice:**

1. A customer submits a loan application (income, credit history, etc.)
2. The data is cleaned automatically (missing values filled, text converted to numbers)
3. The trained model predicts approve or reject
4. The system shows which factors influenced the decision (feature importance)
5. Borderline or rejected cases can still be reviewed by a human loan officer

---

## Repository structure

```text
Loan-Approval-Predictor/
├── Loan_Approval_Predictor.ipynb   # Full analysis notebook
├── loan_dataset.csv                # Dataset
├── README.md
└── LICENSE
```

---

## Setup and usage

### Requirements

- Python 3.8+
- pandas, numpy, scikit-learn, matplotlib, seaborn, xgboost, jupyter

### Install and run

```bash
python -m venv venv
venv\Scripts\activate   # Windows
pip install --upgrade pip
pip install pandas numpy scikit-learn matplotlib seaborn xgboost jupyter
```

```bash
jupyter notebook Loan_Approval_Predictor.ipynb
```

Run the cells in order to reproduce the full analysis.

---

## Conclusion

This project is a beginner-friendly introduction to machine learning for classification. It covers the full pipeline — from raw data to a working prediction model — including data cleaning, model comparison, evaluation, and explainability.

Even though the problem is simple compared to production banking systems, it introduces the core ideas behind predictive modeling that apply to real-world scenarios.

---

## License

This project is provided under the terms of the existing `LICENSE` file in the repository.
