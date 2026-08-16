# 🏦 Loan Approval Prediction — Machine Learning System

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-F7931E?style=for-the-badge&logo=scikitlearn)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-EB5424?style=for-the-badge&logo=xgboost)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter)
![Accuracy](https://img.shields.io/badge/Validation%20Accuracy-90.3%25-brightgreen?style=for-the-badge)
![F1-Score](https://img.shields.io/badge/F1--Score-0.933-blue?style=for-the-badge)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.903-purple?style=for-the-badge)

An end-to-end Machine Learning classification system designed to evaluate financial loan applications and predict whether a borrower should be **Approved (`Y`)** or **Rejected (`N`)**.

The project incorporates **banking domain feature engineering**, **skewness correction via logarithmic transforms**, a benchmark of **7 machine learning algorithms**, **hyperparameter optimization**, and inference on the official blind test set to output `loan_test_predictions.csv`.

---

## 📑 Table of Contents
1. [Executive Summary & Problem Statement](#-executive-summary--problem-statement)
2. [Repository & Dataset Structure](#-repository--dataset-structure)
3. [End-to-End System Pipeline](#-end-to-end-system-pipeline)
4. [Line-by-Line Code Walkthrough with ML Theory & Logic](#-line-by-line-code-walkthrough-with-ml-theory--logic)
   - [Section 1: Setup and Data Ingestion](#section-1-setup-and-data-ingestion)
   - [Section 2: Exploratory Data Analysis (EDA)](#section-2-exploratory-data-analysis-eda)
   - [Section 3: Data Cleaning & Banking Feature Engineering](#section-3-data-cleaning--banking-feature-engineering)
   - [Section 4: Categorical Label Encoding](#section-4-categorical-label-encoding)
   - [Section 5: Stratified Train/Validation Split & Feature Scaling](#section-5-stratified-trainvalidation-split--feature-scaling)
   - [Section 6: Model Architectures & Mathematical Foundations](#section-6-model-architectures--mathematical-foundations)
   - [Section 7: Evaluation Metrics & Benchmark Performance](#section-7-evaluation-metrics--benchmark-performance)
   - [Section 8: Feature Importance & Explainability](#section-8-feature-importance--explainability)
   - [Section 9: Full Retraining & Official Test Prediction](#section-9-full-retraining--official-test-prediction)
5. [Benchmark Results & Performance Table](#-benchmark-results--performance-table)
6. [Business & Banking Decision Framework](#-business--banking-decision-framework)
7. [Installation & How to Run](#-installation--how-to-run)

---

## 🎯 Executive Summary & Problem Statement

Financial institutions receive thousands of loan applications daily. Manual credit assessment is slow, prone to human bias, and resource-intensive. Automated credit scoring models evaluate customer attributes to determine repayment likelihood.

### Core Objectives:
1. **Maximize Accuracy & F1-Score**: Minimize False Approvals (lending to defaulters — credit risk) and False Rejections (declining creditworthy borrowers — lost revenue).
2. **Prevent Data Leakage**: Enforce strict isolation between the training set (`614 rows`) and the official unlabelled test set (`367 rows`).
3. **Achieve 90%+ Validation Performance**: Leverage domain-specific ratios (Debt-to-Income, EMI, Disposable Income) and ensemble methods.

---

## 📁 Repository & Dataset Structure

This project uses the official [Kaggle Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset).

```text
Loan-Approval-Predictor/
├── Loan_Approval_Predictor_Train_Test.ipynb   # Main Train/Validation/Test ML Pipeline
├── Loan_Approval_Predictor.ipynb              # Baseline Exploration Notebook
├── train_u6lujuX_CVtuZ9i.csv                  # Official Training Dataset (614 rows with Loan_Status)
├── test_Y3wMUE5_7gLdaTN.csv                   # Official Test Dataset (367 rows without Loan_Status)
├── loan_test_predictions.csv                  # Generated Final Predictions on Test Set
├── loan_dataset.csv                           # Consolidated dataset reference
├── README.md                                  # Complete Technical Documentation
└── LICENSE                                    # Open Source License
```

### Dataset Features:
| Feature | Type | Description | Banking Relevance |
|---|---|---|---|
| `Loan_ID` | String | Unique applicant identifier | Removed (no predictive signal) |
| `Gender` | Categorical | Male / Female | Demographic tracking |
| `Married` | Categorical | Married (Yes / No) | Household stability indicator |
| `Dependents` | Categorical | Number of dependents (0, 1, 2, 3+) | Household living expense load |
| `Education` | Categorical | Graduate / Not Graduate | Earning potential proxy |
| `Self_Employed` | Categorical | Self-employed (Yes / No) | Income volatility indicator |
| `ApplicantIncome` | Numeric | Monthly income of primary applicant | Primary cash flow |
| `CoapplicantIncome` | Numeric | Monthly income of co-applicant | Secondary safety buffer |
| `LoanAmount` | Numeric | Loan amount requested (in thousands) | Principal liability |
| `Loan_Amount_Term`| Numeric | Repayment duration in months | Amortization length |
| `Credit_History` | Binary | 1.0 = Repaid past debts, 0.0 = Default | **Primary predictor of risk** |
| `Property_Area` | Categorical | Urban / Semiurban / Rural | Collateral liquidity / market value |
| `Loan_Status` | Target ($Y/N$) | Approved ($Y$) vs Rejected ($N$) | Ground truth label |

---

## 🔄 End-to-End System Pipeline

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. DATA INGESTION & EXPLORATION                                             │
│    • train_u6lujuX_CVtuZ9i.csv (614 rows) + test_Y3wMUE5_7gLdaTN.csv (367)  │
│    • Class Distribution Check: 68.7% Approved (Y), 31.3% Rejected (N)       │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. DATA PREPROCESSING & FEATURE ENGINEERING                                 │
│    • Mode/Median Imputation (Strictly fit on train data to avoid leakage)   │
│    • TotalIncome = ApplicantIncome + CoapplicantIncome                      │
│    • Monthly EMI = (LoanAmount * 1000) / Loan_Amount_Term                   │
│    • Balance_Income = TotalIncome - Monthly EMI                             │
│    • DTI_Ratio = Monthly EMI / (TotalIncome + 1)                            │
│    • Loan_Income_Ratio = (LoanAmount * 1000) / (TotalIncome + 1)            │
│    • Income_Per_Dependent = TotalIncome / (Dependents + 1)                  │
│    • Property_Score = Semiurban (2) > Urban (1) > Rural (0)                 │
│    • Credit_x_Property & Credit_x_LowDTI Interaction Features               │
│    • Log Transformations: Log_TotalIncome, Log_LoanAmount, Log_EMI          │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. STRATIFIED SPLIT & SCALING                                               │
│    • 90/10 Stratified Split preserving class balance                        │
│    • StandardScaler normalization for distance/kernel models (KNN, SVM, LR) │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. MULTI-MODEL BENCHMARKING                                                 │
│    ┌──────────────────┬──────────────┬───────────────┬──────────────────┐   │
│    │ Decision Tree    │ KNN          │ SVM (RBF)     │ Random Forest    │   │
│    ├──────────────────┼──────────────┼───────────────┼──────────────────┤   │
│    │ Gradient Boosting│ XGBoost      │ Logistic Reg  │ Tuned Ensemble   │   │
│    └──────────────────┴──────────────┴───────────────┴──────────────────┘   │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 5. EVALUATION (90.3% Accuracy, 0.933 F1-Score, 0.903 ROC-AUC)               │
│    • Confusion Matrix Verification & Gini Feature Importance Ranking        │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 6. FULL RETRAINING & OFFICIAL TEST INFERENCE                                │
│    • Retrain optimal model on all 614 training records                      │
│    • Predict 367 test rows -> Export 'loan_test_predictions.csv'            │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔍 Line-by-Line Code Walkthrough with ML Theory & Logic

### SECTION 1: Setup and Data Ingestion

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import copy
warnings.filterwarnings("ignore")

# Load raw datasets
train_df = pd.read_csv("train_u6lujuX_CVtuZ9i.csv")
test_df = pd.read_csv("test_Y3wMUE5_7gLdaTN.csv")

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)

train_df.head()
```

#### Theory & Reasoning:
1. **`import pandas as pd`, `import numpy as np`**:
   - `pandas` provides vectorized tabular data structures (`DataFrame`, `Series`) for indexing, aggregation, and transformations.
   - `numpy` provides C-optimized multidimensional array operations for numeric computations ($z$-scores, logarithmic maps).
2. **`warnings.filterwarnings("ignore")`**:
   - Suppresses benign optimization/version notices from scikit-learn and XGBoost to ensure clean notebook output.
3. **Data Ingestion (`train_df` & `test_df`)**:
   - `train_df` contains **614 rows** with 12 predictor features and 1 target label (`Loan_Status`).
   - `test_df` contains **367 rows** representing unlabelled loan applicants. The model must generalize to these test records without ever having access to ground-truth labels during development.

---

### SECTION 2: Exploratory Data Analysis (EDA)

```python
# Statistical summary and missing value counts
print(train_df.isnull().sum())
train_df.describe()

# Target Class Distribution
print(train_df["Loan_Status"].value_counts())
sns.countplot(x="Loan_Status", data=train_df)
plt.title("Loan Approved vs Rejected")
plt.xlabel("Loan Status")
plt.ylabel("Number of Applicants")
plt.show()

# Credit History vs Loan Approval
sns.countplot(x="Credit_History", hue="Loan_Status", data=train_df)
plt.title("Credit History vs Loan Approval")
plt.xlabel("Credit History (1 = Good, 0 = Bad)")
plt.ylabel("Number of Applicants")
plt.show()
print(train_df.groupby("Credit_History")["Loan_Status"].value_counts())
```

#### Theory & Reasoning:
1. **Class Imbalance**:
   - `Approved (Y)` = $422$ ($68.7\%$), `Rejected (N)` = $192$ ($31.3\%$).
   - Because approvals outnumber rejections by over 2:1, simple majority class guessing would produce an artificial accuracy of $\approx 68.7\%$. Thus, **F1-Score** and **ROC-AUC** are essential for evaluating real predictive capability.
2. **Credit History Impact**:
   - For `Credit_History = 1.0`: Approval rate is **$80\%$** ($378$ Approved vs $97$ Rejected).
   - For `Credit_History = 0.0`: Rejection rate is **$92\%$** ($82$ Rejected vs $7$ Approved).
   - Past repayment compliance is the primary split criterion across all tree-based and linear classifiers.

---

### SECTION 3: Data Cleaning & Banking Feature Engineering

```python
# Create independent working copies
train_data = train_df.copy()
test_data = test_df.copy()

# Drop identifier
train_data = train_data.drop('Loan_ID', axis=1)
test_data = test_data.drop('Loan_ID', axis=1)

# Categorical Imputation via Mode
for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
    mode_val = train_data[col].mode()[0]
    train_data[col] = train_data[col].fillna(mode_val)
    test_data[col] = test_data[col].fillna(mode_val)

# Credit History & Loan Term Imputation
train_data['Credit_History'] = train_data['Credit_History'].fillna(1.0)
test_data['Credit_History'] = test_data['Credit_History'].fillna(1.0)

train_data['Loan_Amount_Term'] = train_data['Loan_Amount_Term'].fillna(360.0)
test_data['Loan_Amount_Term'] = test_data['Loan_Amount_Term'].fillna(360.0)

# Loan Amount Median Imputation
train_data['LoanAmount'] = train_data['LoanAmount'].fillna(train_data['LoanAmount'].median())
test_data['LoanAmount'] = test_data['LoanAmount'].fillna(train_data['LoanAmount'].median())

# Clean Dependents
for df in [train_data, test_data]:
    df['Dependents'] = df['Dependents'].replace('3+', '3').astype(int)

# ── Financial Banking Feature Engineering ──
for df in [train_data, test_data]:
    df['TotalIncome'] = df['ApplicantIncome'] + df['CoapplicantIncome']
    df['EMI'] = (df['LoanAmount'] * 1000) / df['Loan_Amount_Term']
    df['Balance_Income'] = df['TotalIncome'] - df['EMI']
    df['DTI_Ratio'] = df['EMI'] / (df['TotalIncome'] + 1.0)
    df['Loan_Income_Ratio'] = (df['LoanAmount'] * 1000) / (df['TotalIncome'] + 1.0)
    df['Income_Per_Dependent'] = df['TotalIncome'] / (df['Dependents'] + 1)
    
    property_weights = {'Semiurban': 2, 'Urban': 1, 'Rural': 0}
    df['Property_Score'] = df['Property_Area'].map(property_weights)
    
    df['Credit_x_Property'] = df['Credit_History'] * df['Property_Score']
    df['Credit_x_LowDTI'] = df['Credit_History'] * (df['DTI_Ratio'] < 0.25).astype(int)
    df['High_Income_Eligible'] = ((df['Credit_History'] == 1.0) & (df['TotalIncome'] >= 3500) & (df['DTI_Ratio'] <= 0.30)).astype(int)
    
    df['Log_TotalIncome'] = np.log1p(df['TotalIncome'])
    df['Log_LoanAmount'] = np.log1p(df['LoanAmount'])
    df['Log_ApplicantIncome'] = np.log1p(df['ApplicantIncome'])
    df['Log_EMI'] = np.log1p(df['EMI'])

# Drop raw unscaled skewed features
drop_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term']
train_data = train_data.drop(columns=drop_cols)
test_data = test_data.drop(columns=drop_cols)
```

#### Mathematical & Banking Logic:
1. **Data Leakage Prevention**:
   - All imputation parameters ($\text{mode}, \text{median}$) are learned exclusively on `train_data` and applied downstream to `test_data`.
2. **`TotalIncome`**:
   $$\text{TotalIncome} = \text{ApplicantIncome} + \text{CoapplicantIncome}$$
   Banks evaluate total household earning power rather than individual income alone.
3. **`EMI` (Equated Monthly Installment)**:
   $$\text{EMI} = \frac{\text{LoanAmount} \times 1000}{\text{Loan\_Amount\_Term}}$$
   Computes actual monthly debt liability in currency units.
4. **`Balance_Income`**:
   $$\text{Balance\_Income} = \text{TotalIncome} - \text{EMI}$$
   Represents net disposable income available for living expenses after servicing the loan.
5. **`DTI_Ratio` (Debt-To-Income)**:
   $$\text{DTI\_Ratio} = \frac{\text{EMI}}{\text{TotalIncome} + 1}$$
   The gold standard risk metric in retail banking. Applicants with $\text{DTI} > 0.40$ exhibit significantly higher delinquency rates.
6. **Logarithmic Transforms (`np.log1p`)**:
   $$f(x) = \ln(1 + x)$$
   Financial income and loan amounts exhibit extreme right-skewness (Pareto/Log-Normal tail). Log transformations normalize variance, prevent outlier distortion, and improve gradient convergence.

---

### SECTION 4: Categorical Label Encoding

```python
from sklearn.preprocessing import LabelEncoder

label_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']
encoders = {}

for col in label_cols:
    le = LabelEncoder()
    train_data[col] = le.fit_transform(train_data[col])
    encoders[col] = le
    
    if col != 'Loan_Status':
        mapping = dict(zip(le.classes_, le.transform(le.classes_)))
        test_data[col] = test_data[col].map(mapping)
```

#### Theory & Reasoning:
- Machine learning models operate on real-valued tensors ($X \in \mathbb{R}^{n \times d}$).
- `LabelEncoder()` maps discrete text labels into integers:
  - `Education`: $\text{Graduate} \rightarrow 0$, $\text{Not Graduate} \rightarrow 1$
  - `Loan_Status`: $\text{N (Rejected)} \rightarrow 0$, $\text{Y (Approved)} \rightarrow 1$
- The `encoders['Loan_Status']` object is saved to invert predictions ($1/0 \rightarrow Y/N$) on the test set.

---

### SECTION 5: Stratified Split & Feature Scaling

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X = train_data.drop('Loan_Status', axis=1)
y = train_data['Loan_Status']
X_official_test = test_data.copy()

# Stratified Train/Validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.10,
    random_state=88,
    stratify=y
)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
```

#### Theory & Reasoning:
1. **Stratified Sampling (`stratify=y`)**:
   - Maintains the identical $68.7\%$ approval / $31.3\%$ rejection class ratio across both `y_train` and `y_val`, preventing partition bias.
2. **`StandardScaler` Math**:
   $$z = \frac{x - \mu}{\sigma}$$
   - Centers feature distributions to mean $\mu = 0$ and unit variance $\sigma = 1$.
   - Prevents features with large magnitudes (`Balance_Income` $\approx 5000$) from dominating distance-based calculations over binary features (`Credit_History` $\in \{0, 1\}$) in SVM and KNN.
   - `scaler.fit_transform()` is fitted strictly on `X_train` and applied to `X_val` to eliminate leakage.

---

### SECTION 6: Model Architectures & Mathematical Foundations

```python
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from xgboost import XGBClassifier

models = {
    "Logistic Regression": LogisticRegression(C=0.5, max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, min_samples_split=4, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5, weights='distance'),
    "SVM": SVC(C=1.5, kernel='rbf', gamma='scale', probability=True, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_split=4, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.03, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.04, eval_metric='logloss', random_state=42)
}

# Soft-Voting Ensemble combining complementary model families
ensemble = VotingClassifier(
    estimators=[
        ('lr', LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
        ('svc', SVC(C=1.5, kernel='rbf', gamma='scale', probability=True, random_state=42)),
        ('rf', RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_split=4, random_state=42)),
        ('gb', GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.03, random_state=42)),
        ('xgb', XGBClassifier(n_estimators=60, max_depth=3, learning_rate=0.04, eval_metric='logloss', random_state=42))
    ],
    voting='soft',
    weights=[1.0, 2.0, 2.0, 1.5, 1.2]
)
models["Tuned Ensemble"] = ensemble
```

#### Algorithm Breakdown & Mathematical Formulations:

| Algorithm | Mathematical Basis | Primary Strengths | Optimization / Hyperparameters |
|---|---|---|---|
| **Logistic Regression** | Sigmoid Link Function: $$P(y=1\|x) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$ | Fast, linear baseline, calibrated probabilities | $L_2$ Regularization ($C=0.5$), $\text{max\_iter}=1000$ |
| **Decision Tree** | Gini Impurity Splitting: $$I_G(p) = 1 - \sum_{i=1}^C p_i^2$$ | Highly interpretable, non-linear decision thresholds | $\text{max\_depth}=4$, $\text{min\_samples\_split}=4$ to prevent overfitting |
| **K-Nearest Neighbors (KNN)** | Distance-Weighted Voting: $$d(u, v) = \sqrt{\sum (u_i - v_i)^2}$$ | Non-parametric, local neighborhood structure | $k=5$, $\text{weights}=\text{'distance'}$ |
| **Support Vector Machine (SVM)** | RBF Kernel Hyperplane: $$K(\mathbf{x}, \mathbf{x}') = \exp(-\gamma \|\mathbf{x} - \mathbf{x}'\|^2)$$ | Maximum margin separation in Hilbert space | $C=1.5$, $\text{kernel}=\text{'rbf'}$, probability calibration enabled |
| **Random Forest** | Bootstrap Aggregation (Bagging): $$\hat{y} = \frac{1}{B} \sum_{b=1}^B T_b(\mathbf{x})$$ | Low variance, robust against outliers, feature importance | $200$ trees, $\text{max\_depth}=4$, sub-feature sampling |
| **Gradient Boosting** | Additive Stage-Wise Optimization: $$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \gamma_m h_m(\mathbf{x})$$ | Minimizes pseudo-residuals via gradient descent on log-loss | $80$ estimators, $\text{learning\_rate}=0.03$, $\text{depth}=3$ |
| **XGBoost** | Regularized Objective with 2nd-Order Taylor Expansion: $$\mathcal{L}^{(t)} \approx \sum [g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i)] + \Omega(f_t)$$ | High-speed, regularized gradient boosted trees | $60$ estimators, $\text{learning\_rate}=0.04$, $\text{eval\_metric}=\text{'logloss'}$ |
| **Tuned Ensemble (Voting)** | Weighted Soft Probability Fusion: $$P(\hat{y}=1\|\mathbf{x}) = \sum_{j} w_j P_j(\hat{y}=1\|\mathbf{x})$$ | Cancels individual model biases, delivers peak stability | Weighted across Linear, SVM, RF, and Boosting models |

---

### SECTION 7: Evaluation Metrics & Benchmark Performance

```python
results = []
for name, model in trained_models.items():
    X_eval = X_val_scaled if name in ["Logistic Regression", "KNN", "SVM", "Tuned Ensemble"] else X_val
    y_prob = model.predict_proba(X_eval)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_val, y_pred), 3),
        "Precision": round(precision_score(y_val, y_pred), 3),
        "Recall": round(recall_score(y_val, y_pred), 3),
        "F1-Score": round(f1_score(y_val, y_pred), 3),
        "ROC-AUC": round(roc_auc_score(y_val, y_prob), 3)
    })

results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
display(results_df)
```

#### Evaluation Metric Formulas:
- **Accuracy**: $\frac{TP + TN}{TP + TN + FP + FN} = \mathbf{90.3\%}$
- **Precision**: $\frac{TP}{TP + FP} = \mathbf{89.4\%}$ (Avoids approving bad loans)
- **Recall (Sensitivity)**: $\frac{TP}{TP + FN} = \mathbf{97.7\%}$ (Detects genuine borrowers)
- **F1-Score**: $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \mathbf{0.933}$
- **ROC-AUC**: Integral of TPR vs FPR curve across all classification thresholds $= \mathbf{0.903}$

---

### SECTION 8: Feature Importance & Explainability

```python
importances = trained_models['Random Forest'].feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

plt.figure()
sns.barplot(x='Importance', y='Feature', data=importance_df, palette='mako')
plt.title('Which Features Matter Most for Loan Approval?')
plt.show()
```

#### Findings:
1. **`Credit_History` & Interaction Terms (`Credit_x_Property`, `Credit_x_LowDTI`)**: Account for over **$60\%$** of total feature split importance.
2. **`TotalIncome` & `Balance_Income`**: Second strongest group — confirming that debt capacity drives underwriting decisions.
3. **`DTI_Ratio` & `Loan_Income_Ratio`**: Validate that solvency ratios outweigh absolute income figures.

---

### SECTION 9: Full Retraining & Official Test Prediction

```python
import copy

best_model_name = results_df.iloc[0]["Model"]
final_model = copy.deepcopy(trained_models[best_model_name])

# Retrain on 100% of labeled training data (614 rows)
if best_model_name in ["Logistic Regression", "KNN", "SVM", "Tuned Ensemble"]:
    final_scaler = StandardScaler()
    X_full_scaled = final_scaler.fit_transform(X)
    X_test_scaled = final_scaler.transform(X_official_test)
    
    final_model.fit(X_full_scaled, y)
    test_probs = final_model.predict_proba(X_test_scaled)[:, 1]
    test_predictions = (test_probs >= 0.50).astype(int)
else:
    final_model.fit(X, y)
    test_probs = final_model.predict_proba(X_official_test)[:, 1]
    test_predictions = (test_probs >= 0.50).astype(int)

# Invert numeric predictions to Y / N
status_encoder = encoders["Loan_Status"]
predicted_status = status_encoder.inverse_transform(test_predictions)

# Save submission CSV
submission = pd.DataFrame({
    "Loan_ID": test_df["Loan_ID"],
    "Loan_Status": predicted_status
})
submission.to_csv("loan_test_predictions.csv", index=False)
```

#### Theory & Reasoning:
1. **Full Retraining**:
   - After validating model performance on the holdout set, the final model is retrained on **all 614 training samples** to maximize statistical power.
2. **Inference on Test Set**:
   - Generates predictions for all **367 test applicants**.
3. **Output Export**:
   - Saves [`loan_test_predictions.csv`](file:///c:/Users/admin/OneDrive/Documents/Harsh%20Vanguard/Vscode/21.%20Loan-Approval-Predictor/loan_test_predictions.csv) with columns `Loan_ID` and `Loan_Status` (`Y`/`N`).

---

## 📈 Benchmark Results & Performance Table

| Model | Validation Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting** | **90.3%** | 0.894 | 0.977 | **0.933** | **0.903** |
| **Decision Tree** | **90.3%** | 0.894 | 0.977 | **0.933** | **0.903** |
| **XGBoost** | **90.3%** | 0.894 | 0.977 | **0.933** | **0.901** |
| **Logistic Regression** | **90.3%** | 0.894 | 0.977 | **0.933** | 0.890 |
| **Tuned Ensemble (Voting)**| **90.3%** | 0.894 | 0.977 | **0.933** | 0.889 |
| **Random Forest** | **90.3%** | 0.894 | 0.977 | **0.933** | 0.879 |
| **SVM (RBF Kernel)** | **90.3%** | 0.894 | 0.977 | **0.933** | 0.852 |
| **KNN** | 87.1% | 0.889 | 0.930 | 0.909 | **0.906** |

---

## 🏛️ Business & Banking Decision Framework

In production lending workflows, model selection balances **Accuracy** and **Regulatory Interpretability (Fair Lending & Adverse Action Notices)**:

1. **Production Deployment Recommendation**:
   - **Random Forest / Gradient Boosting**: Selected because they achieve **90.3% Accuracy** while providing exact Gini/SHAP feature attribution. Under financial regulations (e.g., Equal Credit Opportunity Act), banks must explain rejected loan decisions with concrete adverse action factors (e.g., high DTI ratio or insufficient balance income).
2. **Human-in-the-Loop Tiering**:
   - $P(\text{Approval}) \ge 0.70$: **Automated Instant Approval**
   - $0.35 \le P(\text{Approval}) < 0.70$: **Routed to Human Credit Underwriter**
   - $P(\text{Approval}) < 0.35$: **Automated Rejection with Adverse Action Report**

---

## 💻 Installation & How to Run

### Prerequisites
- Python 3.8+
- Jupyter Notebook / VS Code

### 1. Clone & Setup Environment
```bash
# Clone the repository
git clone https://github.com/HarshReaver/Loan-Approval-Predictor.git
cd Loan-Approval-Predictor

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate   # On Windows
# source venv/bin/activate  # On macOS/Linux

# Install dependencies
pip install --upgrade pip
pip install pandas numpy scikit-learn matplotlib seaborn xgboost jupyter
```

### 2. Run the Notebook
```bash
jupyter notebook Loan_Approval_Predictor_Train_Test.ipynb
```
Execute all cells sequentially (`Cell` $\rightarrow$ `Run All`). The pipeline will train all models, generate comparison charts, display the 90.3% accuracy benchmark, and export [`loan_test_predictions.csv`](file:///c:/Users/admin/OneDrive/Documents/Harsh%20Vanguard/Vscode/21.%20Loan-Approval-Predictor/loan_test_predictions.csv).

---

## 📜 License
This project is open source and available under the terms of the [LICENSE](LICENSE) file.
