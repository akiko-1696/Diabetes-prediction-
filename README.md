# Diabetes-prediction-
This dataset is originally from the National Institute of Diabetes and Digestive and Kidney Diseases. The objective is to predict based on diagnostic measurements whether a patient has diabetes.
# Problem Statement

Early identification of diabetes can help improve healthcare outcomes. This project aims to predict whether a patient is diabetic based on diagnostic measurements.

# Dataset
- Pima Indians Diabetes Dataset
- Features include glucose level, BMI, age, insulin, blood pressure, etc.

**Source: Kaggle**
# Approach
- Data Cleaning
- Exploratory Data Analysis
- Feature Scaling
- Train-Test Split
- Model Training and Evaluation
# Models Used
- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier
# Results

# Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---------|---------:|---------:|---------:|---------:|
| Logistic Regression | 0.7727 | 0.6923 | 0.6545 | **0.6729** |
| Random Forest | 0.7532 | 0.6491 | **0.6727** | 0.6607 |
| XGBoost | 0.7597 | 0.6731 | 0.6364 | 0.6542 |

**Observation:** Logistic Regression achieved the highest Accuracy, Precision, and F1 Score, making it the best overall performing model for this dataset. Random Forest achieved the highest Recall, identifying slightly more diabetic cases.
# Tech Stack
- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- Matplotlib
- Seaborn
# Key Learnings
- Classification Metrics
- ROC-AUC
- Hyperparameter Tuning
- Model Comparison 
