# Diabetes Prediction Using Machine Learning

A comparative machine learning study on diabetes classification using the Pima Indians Diabetes Dataset, focusing on reproducible preprocessing, model selection and recall-oriented classification threshold optimization.

## Dataset

The dataset contains 768 observations, eight predictor variables and a binary diabetes outcome.

Exploratory data analysis identified:

- 48.70% missing insulin measurements.
- 29.56% missing skin thickness measurements.
- A missingness correlation of 0.66 between insulin and skin thickness.
- Glucose as the feature with the highest observed correlation with the target (0.49).
- Moderate class imbalance, with 34.9% positive observations.

## Methodology

- Conversion of physiologically implausible zero measurements to missing values.
- Stratified 80:20 train-test split.
- Median imputation and standardization using scikit-learn pipelines.
- Five-fold stratified cross-validation.
- Majority-class baseline comparison.
- Hyperparameter optimization using GridSearchCV.
- Model selection based on ROC-AUC.
- Classification threshold optimization using out-of-fold training predictions and the F2 score.
- Held-out test-set evaluation.
- Feature interpretation using standardized logistic regression coefficients.

## Model Comparison

| Model | Initial CV ROC-AUC | Tuned CV ROC-AUC |
|---|---:|---:|
| Majority-class baseline | 0.5000 | — |
| Logistic Regression | 0.8434 | 0.8450 |
| Random Forest | 0.8154 | 0.8387 |
| XGBoost | 0.7823 | 0.8344 |

Logistic Regression was selected based on its cross-validation performance and interpretability.

## Test-Set Performance

| Metric | Default Threshold | Optimized Threshold |
|---|---:|---:|
| Threshold | 0.5000 | 0.2562 |
| Accuracy | 70.78% | 67.53% |
| Precision | 57.14% | 52.04% |
| Recall | 66.67% | 94.44% |
| Specificity | 73.00% | 53.00% |
| F1 Score | 0.6154 | 0.6711 |
| ROC-AUC | 0.8104 | 0.8104 |
| Average Precision | 0.6653 | 0.6653 |
| False Negatives | 18 | 3 |
| False Positives | 27 | 47 |

Threshold optimization increased recall by 27.77 percentage points and reduced false negatives by 83.33%, with a corresponding increase in false positives.

## Installation

```bash
git clone https://github.com/akiko-1696/Diabetes-prediction-.git
cd Diabetes-prediction-
python -m venv .venv
pip install -r requirements.txt
```

Activate the virtual environment before installing dependencies.

Run the notebooks in sequence:

1. `01_data_analysis.ipynb`
2. `02_model_training.ipynb`

To demonstrate inference using the exported model:

```bash
python predict.py
```

## Technologies

Python, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, XGBoost, Joblib and Jupyter Notebook.

## Limitations

The dataset is relatively small, contains substantial missing measurements and represents a specific demographic population. Initial exploratory analysis was conducted on the full dataset. Tuned cross-validation estimates may be optimistic due to model selection on the same folds.

The model has not undergone external validation or probability calibration. The optimized classification threshold represents an experimental recall-oriented objective rather than a clinically established decision rule.

This project is intended for educational and machine learning research purposes, not clinical diagnosis.