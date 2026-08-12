# Loan Approval Predictor

A small machine learning project that predicts whether a loan will be approved using the provided dataset. The repository contains a Jupyter notebook with data exploration, preprocessing, model training, and evaluation.

## Repository Contents

- `Loan_Approval_Predictor.ipynb` — Jupyter notebook with the full analysis and modeling pipeline.
- `loan_dataset.csv` — Dataset used for training and evaluation.
- `LICENSE` — Project license.

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- jupyter

You can install the common dependencies with:

```bash
python -m venv venv
venv\Scripts\activate   # Windows
pip install --upgrade pip
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

## Usage

1. Activate the virtual environment.
2. Start Jupyter and open the notebook:

```bash
jupyter notebook Loan_Approval_Predictor.ipynb
```

3. Run the notebook cells to reproduce the analysis, training, and evaluation.

The notebook walks through:

- Exploratory data analysis (EDA)
- Data cleaning and preprocessing
- Feature engineering
- Training baseline models (e.g., Logistic Regression, Random Forest)
- Model evaluation and simple interpretation

## Results

See the notebook for model metrics (accuracy, precision, recall, confusion matrix) and visualizations. Results and model performance are reported in the final notebook cells.

## Contributing

Feel free to open issues or submit pull requests. If you'd like to extend the project, consider:

- Adding additional models and hyperparameter tuning
- Creating a script to run training and evaluation from the command line
- Packaging the trained model for inference

## License

This project is provided under the terms of the existing `LICENSE` file in the repository.

---

Updated README. See the Jupyter notebook for details and experiments.
