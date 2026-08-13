# Loan Approval Prediction

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-F7931E?style=for-the-badge&logo=scikitlearn) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter)

This project builds a simple machine learning model to predict whether a loan application should be approved or rejected based on applicant information.

It is designed for beginners who want to understand the full workflow of a real classification problem: loading data, cleaning it, training multiple models, comparing performance, and interpreting the result.

---

## Why this project matters

Loan approval decisions are important for both the applicant and the lender. A bank must make careful decisions, but manually reviewing every application is slow and inconsistent.

This project shows a simple way to automate part of that decision-making process using historical loan data and machine learning.

---

## Project goal

The goal is to train a classifier that can predict whether a borrower is likely to have their loan approved based on features such as:

- income
- credit history
- amount requested
- marital status
- education
- property area

The notebook compares several machine learning algorithms and evaluates which one performs best on this dataset.

---

## Dataset

This project uses the Loan Prediction Problem dataset from Kaggle. It contains information about loan applicants and their approval status.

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

## How the workflow works

```text
Raw loan data
   ↓
Clean missing values
   ↓
Convert text data into numbers
   ↓
Split data into train/test sets
   ↓
Train multiple models
   ↓
Compare model performance
   ↓
Choose the best-performing model
```

This is the standard pattern used in many beginner-friendly machine learning projects.

---

## Models used

The project compares five classification models:

- Decision Tree
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Random Forest
- XGBoost

Each model learns patterns from past training data and then predicts whether a new applicant would likely be approved.

---

## Evaluation metrics

The models are compared using several important metrics:

- Accuracy: overall correctness
- Precision: how often approved predictions are correct
- Recall: how many actual approvals were detected
- F1-score: balance between precision and recall
- ROC-AUC: how well the model separates approved from rejected cases

These metrics help us understand not just whether the model is right on average, but also how well it performs on the relevant class.

---

## What the results show

In this project, the best-performing model based on F1-score was SVM, followed closely by KNN and Random Forest.

The model comparison results were:

| Model         | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| ------------- | -------: | --------: | -----: | -------: | ------: |
| SVM           |    0.854 |     0.832 |  0.988 |    0.903 |   0.795 |
| KNN           |    0.846 |     0.830 |  0.976 |    0.897 |   0.776 |
| Random Forest |    0.829 |     0.848 |  0.918 |    0.881 |   0.795 |
| Decision Tree |    0.821 |     0.825 |  0.941 |    0.879 |   0.726 |
| XGBoost       |    0.829 |     0.872 |  0.882 |    0.877 |   0.772 |

This tells us that the SVM model was the strongest choice for this dataset in the current run, while the other models also performed reasonably well.

---

## Why the data cleaning step matters

Real datasets are rarely perfect. They often contain missing values, inconsistent labels, and non-numeric fields.

Before training a model, we:

1. Remove unnecessary columns
2. Fill missing values with sensible defaults
3. Convert categorical text into numeric values
4. Split the data into training and testing sets

This is important because machine learning models cannot work directly with text labels like "Yes" and "No".

---

## Feature importance insight

One important part of the project is understanding which features matter most for predicting loan approval.

The Random Forest model showed that features such as Credit_History were highly influential. This makes sense in real life: a borrower's repayment history is often one of the strongest signals of future repayment behavior.

This is useful because it helps explain the model instead of treating it like a black box.

---

## Repository structure

```text
Loan-Approval-Predictor/
├── Loan_Approval_Predictor.ipynb
├── loan_dataset.csv
├── README.md
└── LICENSE
```

---

## Setup

### Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- xgboost
- jupyter

### Install dependencies

```bash
python -m venv venv
venv\Scripts\activate   # Windows
pip install --upgrade pip
pip install pandas numpy scikit-learn matplotlib seaborn xgboost jupyter
```

---

## Run the project

Open the notebook and run the cells in order:

```bash
jupyter notebook Loan_Approval_Predictor.ipynb
```

You can also read the notebook to follow each step of the analysis and see how the models are trained and evaluated.

---

## Conclusion

This project is a beginner-friendly example of how machine learning can be applied to a real-world classification problem. It shows how data can be prepared, models can be trained, and results can be evaluated in a clear and practical way.

Even though the problem is simple compared to production banking systems, it introduces the core ideas behind predictive modeling, evaluation, and model interpretation.

If you are learning machine learning, this project is a great example of how to work from raw data to a working prediction model.

for name, model in models.items():
if name in ["KNN", "SVM"]:
model.fit(X_train_scaled, y_train)
else:
model.fit(X_train, y_train)
trained_models[name] = model
print(f"{name} has been trained.")

````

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
````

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
