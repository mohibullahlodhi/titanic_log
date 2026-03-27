# Titanic Survival Prediction (Logistic Regression)

This project uses Seaborn's Titanic dataset to build a binary classification model that predicts passenger survival.

## Overview

The notebook includes:

- Data loading from Seaborn (`sns.load_dataset('titanic')`)
- Basic data cleaning and column removal
- Missing value handling
- Encoding categorical features
- Correlation and descriptive analysis
- Train/test split and feature scaling
- Baseline `LogisticRegression` model
- Model evaluation with accuracy, confusion matrix, and classification report
- Hyperparameter tuning using `GridSearchCV`
- Baseline vs tuned model comparison

## File

- `titanic.ipynb`: Main notebook for data preprocessing, training, and evaluation.

## Tech Stack

- Python
- NumPy
- Pandas
- Seaborn
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Installation

Install dependencies:

```powershell
pip install numpy pandas seaborn matplotlib scikit-learn jupyter
```

Start notebook server:

```powershell
jupyter notebook
```

Open `titanic.ipynb` and run all cells in order.

## Pipeline Steps

1. Import required libraries.
2. Load Titanic dataset from Seaborn.
3. Drop high-missing and redundant columns.
4. Fill missing values for numeric/categorical columns.
5. Encode categorical features (`sex`, `embarked`, `alone`).
6. Split data into train/test sets.
7. Scale features with `StandardScaler`.
8. Train baseline logistic regression.
9. Evaluate with metrics and confusion matrix.
10. Tune logistic regression using grid search.
11. Compare baseline and tuned test accuracy.

## Metrics Used

- Accuracy
- Confusion Matrix
- Precision, Recall, F1-score (via classification report)

## Important Note

In the current notebook, these lines assign the output of `fillna(..., inplace=True)` back to the column:

- `df['age'] = df['age'].fillna(df['age'].mean(), inplace=True)`
- `df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)`

This pattern can set the entire column to `None` because inplace operations return `None`. Prefer one of these forms instead:

```python
df['age'] = df['age'].fillna(df['age'].mean())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
```

## Next Improvements

- Add reusable preprocessing pipeline (`ColumnTransformer` + `Pipeline`)
- Add cross-validation summary table
- Track experiments and metrics in a separate report file
- Export final tuned model for inference
