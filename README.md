# Loan Approval Prediction — A Machine Learning Project

Banks get thousands of loan applications every month. Checking each one by hand takes a lot of time.

In this project, we built a simple machine learning system that looks at a person's details, such as income, credit history, and loan amount, and predicts whether their loan will be approved or rejected.

We have:

1. Loaded and explored the data
2. Cleaned the data (fixed missing values and converted text to numbers)
3. Trained 5 different machine learning models
4. Compared how well each model performs
5. Picked the best model and explained why

---

## Repository Contents

- `Loan_Approval_Predictor.ipynb` — notebook containing the full analysis and model-building workflow
- `loan_dataset.csv` — dataset used for training and evaluation
- `LICENSE` — project license

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- jupyter

Install them with:

```bash
python -m venv venv
venv\Scripts\activate   # Windows
pip install --upgrade pip
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

## Usage

1. Activate the virtual environment.
2. Start Jupyter:

```bash
jupyter notebook Loan_Approval_Predictor.ipynb
```

3. Run the notebook cells in order to reproduce the full workflow.

---

## About the Dataset

We are using the Loan Prediction Problem Dataset from Kaggle. It contains information about real loan applicants:

| Column            | Meaning                                                       |
| ----------------- | ------------------------------------------------------------- |
| Gender            | Male / Female                                                 |
| Married           | Applicant's marital status                                    |
| Dependents        | Number of people who depend on the applicant                  |
| Education         | Graduate / Not Graduate                                       |
| Self_Employed     | Is the applicant self-employed?                               |
| ApplicantIncome   | Monthly income of the applicant                               |
| CoapplicantIncome | Monthly income of the co-applicant (if any)                   |
| LoanAmount        | Loan amount requested (in thousands)                          |
| Loan_Amount_Term  | Loan repayment period (in months)                             |
| Credit_History    | Did the applicant repay past loans on time? (1 = Yes, 0 = No) |
| Property_Area     | Urban / Semiurban / Rural                                     |
| Loan_Status       | Target — was the loan approved? (Y = Yes, N = No)             |

---

## Step 1: Import the Libraries & Load the Dataset

The project begins by importing the necessary Python libraries and loading the dataset into a pandas DataFrame.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("loan_dataset.csv")
df.head()
```

We then inspect the dataset size and structure:

```python
print("Number of rows (applicants):", df.shape[0])
print("Number of columns (features):", df.shape[1])
df.info()
```

---

## Step 2: Explore the Data

Before building a model, we need to understand the data. We check for missing values and basic statistics, and look at the target distribution.

```python
df.isnull().sum()
df.describe()
```

```python
print(df['Loan_Status'].value_counts())

sns.countplot(x='Loan_Status', data=df, palette='Set2')
plt.title("Loan Approved vs Rejected")
plt.xlabel("Loan Status")
plt.ylabel("Number of Applicants")
plt.show()
```

We also compare credit history with loan approval:

```python
sns.countplot(x='Credit_History', hue='Loan_Status', data=df, palette='Set1')
plt.title("Credit History vs Loan Approval")
plt.xlabel("Credit History (1 = Good, 0 = Bad)")
plt.ylabel("Number of Applicants")
plt.show()
```

**Observation:** Applicants with a good credit history (1) are approved much more often. This tells us `Credit_History` will likely be an important feature for our model.

We also view the distribution of applicant income:

```python
sns.histplot(df['ApplicantIncome'], bins=40, kde=True)
plt.title("Distribution of Applicant Income")
plt.xlabel("Applicant Income")
plt.ylabel("Number of Applicants")
plt.show()
```

---

## Step 3: Clean the Data

Real-world data is messy. We need to:

1. Fill in missing values
2. Convert text and categories into numbers

We use simple rules:

- For text/category columns, fill missing values with the most common value (the mode)
- For numeric columns, fill missing values with the middle value (the median)

```python
data = df.copy()
data = data.drop('Loan_ID', axis=1)

categorical_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History']
for col in categorical_cols:
    data[col] = data[col].fillna(data[col].mode()[0])

numeric_cols = ['LoanAmount', 'Loan_Amount_Term']
for col in numeric_cols:
    data[col] = data[col].fillna(data[col].median())

print("Missing values remaining:\n", data.isnull().sum())
```

Next, we convert text columns into numbers using `LabelEncoder`:

```python
from sklearn.preprocessing import LabelEncoder

label_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
              'Property_Area', 'Loan_Status']

encoders = {}

for col in label_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    encoders[col] = le

data.head()
```

**What just happened?** For example, in the `Loan_Status` column, `Y` (approved) became `1` and `N` (rejected) became `0`. Now every value in the table is a number, which machine learning models can understand.

---

## Step 4: Split the Data into Features (X) and Target (y) & Scale Them

- `X` = all the applicant information used to make a prediction
- `y` = the target we want to predict — `Loan_Status`

Then we split the data into a training set and a testing set.

```python
from sklearn.model_selection import train_test_split

X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])
```

Some models, such as KNN and SVM, work better when all numbers are on a similar scale. We use `StandardScaler`:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

## Step 5: Train 5 Different Machine Learning Models

We will train and compare 5 popular classification models:

| Model                            | Simple Explanation                                                     |
| -------------------------------- | ---------------------------------------------------------------------- |
| **Decision Tree (CART)**         | Asks a series of yes/no questions to reach a decision                  |
| **KNN** (K-Nearest Neighbors)    | Looks at the "K" most similar past applicants and copies their outcome |
| **SVM** (Support Vector Machine) | Draws the best possible boundary to separate approved from rejected    |
| **Random Forest**                | Builds many decision trees and lets them vote together                 |
| **XGBoost**                      | Builds trees one after another, fixing the mistakes of previous ones   |

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

models = {
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "SVM": SVC(probability=True, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

print("5 models are ready to be trained:", list(models.keys()))
```

We train each model using the version of the data best suited for it:

```python
trained_models = {}

for name, model in models.items():
    if name in ["KNN", "SVM"]:
        model.fit(X_train_scaled, y_train)
    else:
        model.fit(X_train, y_train)
    trained_models[name] = model
    print(f"{name} has been trained.")
```

---

## Step 6: Evaluate Each Model

Training a model is not enough — we must check how good it is using several metrics:

- **Accuracy** → Out of all predictions, how many were correct?
- **Precision** → When the model says approved, how often is it actually right?
- **Recall** → Out of all the loans actually approved, how many did the model catch?
- **F1-score** → A balance between Precision and Recall
- **ROC-AUC** → How well the model separates approved from rejected overall
- **Confusion Matrix** → A table showing correct and incorrect predictions in detail

```python
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

results = []

for name, model in trained_models.items():
    X_te = X_test_scaled if name in ["KNN", "SVM"] else X_test

    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 3),
        "Precision": round(precision_score(y_test, y_pred), 3),
        "Recall": round(recall_score(y_test, y_pred), 3),
        "F1-Score": round(f1_score(y_test, y_pred), 3),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 3)
    })

results_df = pd.DataFrame(results).sort_values(by="F1-Score", ascending=False).reset_index(drop=True)
results_df
```

We can also visualize the accuracy comparison:

```python
plt.figure()
sns.barplot(x="Model", y="Accuracy", data=results_df, palette="viridis")
plt.title("Accuracy Comparison of All Models")
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.show()
```

Confusion matrices are also helpful to understand the model mistakes more clearly:

```python
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for i, (name, model) in enumerate(trained_models.items()):
    X_te = X_test_scaled if name in ["KNN", "SVM"] else X_test
    y_pred = model.predict(X_te)
    cm = confusion_matrix(y_test, y_pred)

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                xticklabels=['Rejected', 'Approved'], yticklabels=['Rejected', 'Approved'])
    axes[i].set_title(name)
    axes[i].set_xlabel("Predicted")
    axes[i].set_ylabel("Actual")

axes[-1].axis('off')
plt.tight_layout()
plt.show()
```

---

## Step 7: Strengths and Limitations of Each Model

| Model             | Strengths                                                         | Limitations                                                           |
| ----------------- | ----------------------------------------------------------------- | --------------------------------------------------------------------- |
| **Decision Tree** | Easy to understand and explain; fast to train                     | Can overfit and memorize training data                                |
| **KNN**           | Simple idea; no training phase needed                             | Slow on large datasets; sensitive to unscaled data and noisy features |
| **SVM**           | Works well when classes are clearly separable                     | Slower to train on large data; harder to interpret                    |
| **Random Forest** | Very accurate; resistant to overfitting; shows feature importance | Slightly harder to explain than a single tree; more memory needed     |
| **XGBoost**       | Usually the most accurate; handles complex patterns well          | More complex to tune; can overfit if not configured carefully         |

---

## Step 8: Which Features Matter Most? (Explainability)

For a bank, it's not enough for the model to just say approved or rejected — they need to know why. This is called **Explainable AI (XAI)**.

We use the Random Forest model to check which features had the biggest influence on its decisions.

```python
importances = trained_models["Random Forest"].feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(7,5))
sns.barplot(x="Importance", y="Feature", data=importance_df, palette="mako")
plt.title("Which Features Matter Most for Loan Approval?")
plt.show()

importance_df
```

**Observation:** `Credit_History` is usually the most important feature — this matches common sense. A person's history of repaying past loans on time is one of the strongest signals of whether they will repay a new loan.

---

## Step 9: Final Model Comparison and Recommendation

```python
results_df
```

```python
best_model_name = results_df.iloc[0]['Model']
print(f"Based on our evaluation, the recommended model is: {best_model_name}")
```

### Which Model Should a Bank Actually Use?

The table above shows the model with the highest F1-Score for this run — but picking a model for a real bank is not just about one number. There are two things to balance:

1. **Raw performance** (Accuracy, Precision, Recall, F1, ROC-AUC) — shown in the table above. Your run's top scorer may change slightly each time you re-run, because some models involve randomness.
2. **Explainability** — can the bank clearly explain why an applicant was rejected? This matters a lot for trust and for regulations in the finance industry.

Here's how the 5 models generally trade off:

- **SVM / KNN** often score very well on raw metrics for a clean, medium-sized dataset like this one, but they behave like a black box — it's hard to explain why they made a specific decision.
- **Decision Tree** is easiest to explain, but it is usually the least accurate and can overfit.
- **Random Forest** and **XGBoost** usually offer the best blend of strong accuracy and explainability through feature importance.

> **Recommendation for real-world deployment:** Even if SVM or KNN edges ahead in a given run, **Random Forest** is a strong practical choice for a bank, because its accuracy is close to the top performers while still being explainable. If the bank's priority is squeezing out the last bit of accuracy and explainability is handled separately, **XGBoost** is worth considering too.

> **Important real-world note:** Before deploying any model, banks must also check it for fairness — for example, making sure it doesn't unfairly reject people based on gender. This is beyond the scope of this beginner notebook, but it is a very important next step.

---

## Step 10: Simple System Architecture

Here is how this model would fit into a real bank's loan approval system:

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

**Workflow explained simply:**

1. A customer submits a loan application (income, credit history, etc.)
2. The data is cleaned automatically (missing values filled, text converted to numbers)
3. The trained Random Forest model predicts approve or reject
4. The system also shows which factors influenced the decision (feature importance)
5. Borderline or rejected cases can still be reviewed by a human loan officer before a final decision

---

## Conclusion

In this beginner project, we:

- Loaded and explored a real loan applicant dataset
- Cleaned missing data and converted text into numbers
- Trained and compared 5 machine learning models
- Evaluated them using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix
- Identified the most important features using Explainable AI
- Recommended the best model for real-world use in a bank

This project is a practical introduction to machine learning for classification problems and demonstrates how data science can help automate decisions in a financial setting.

## License

This project is provided under the terms of the existing `LICENSE` file in the repository.
