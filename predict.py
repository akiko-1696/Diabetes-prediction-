import joblib
import pandas as pd
import numpy as np
from pathlib import Path

model_path = (
    Path(__file__).resolve().parent
    / "models"
    / "diabetes_model.joblib"
)

artifact = joblib.load(model_path)


def predict_diabetes(patient_data):

    X = pd.DataFrame(
        [patient_data],
        columns=artifact["features"]
    )

    zero_cols = artifact["zero_as_missing"]

    X[zero_cols] = X[zero_cols].replace(0, np.nan)

    probability = artifact["pipeline"].predict_proba(X)[0, 1]

    prediction = int(
        probability >= artifact["threshold"]
    )

    return {
        "model_score": round(float(probability), 4),
        "prediction": prediction,
        "threshold": round(artifact["threshold"], 4)
    }


if __name__ == "__main__":

    sample = {
        "Pregnancies": 3,
        "Glucose": 145,
        "BloodPressure": 72,
        "SkinThickness": 25,
        "Insulin": 130,
        "BMI": 34.5,
        "DiabetesPedigreeFunction": 0.5,
        "Age": 42
    }

    print(predict_diabetes(sample))