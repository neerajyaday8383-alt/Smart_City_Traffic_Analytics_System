"""
predict.py

Load trained model and predict traffic volume.
"""

import joblib
import pandas as pd


def load_model(model_path="models/random_forest_model.pkl"):
    """
    Load trained model.
    """

    model = joblib.load(model_path)

    return model


def predict_traffic(
    model,
    junction,
    year,
    month,
    day,
    hour,
    minute,
    weekday
):
    """
    Predict vehicle count.
    """

    input_data = pd.DataFrame({
        "Junction": [junction],
        "Year": [year],
        "Month": [month],
        "Day": [day],
        "Hour": [hour],
        "Minute": [minute],
        "Weekday": [weekday]
    })

    prediction = model.predict(input_data)

    return prediction[0]