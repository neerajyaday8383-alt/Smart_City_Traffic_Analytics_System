"""
model.py

Train, evaluate and save the Random Forest Regression model.
"""

import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

def save_metrics(metrics,
                 path="models/model_metrics.pkl"):
    """
    Save evaluation metrics.
    """

    joblib.dump(
        metrics,
        path
    )

    print("Metrics saved successfully.")

def train_model(X_train, y_train):
    """
    Train Random Forest Regressor.
    """

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        max_depth=15,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model


# def evaluate_model(model, X_test, y_test):
#     """
#     Evaluate model performance.
#     """

#     predictions = model.predict(X_test)

#     mae = mean_absolute_error(y_test, predictions)

#     mse = mean_squared_error(y_test, predictions)

#     rmse = mse ** 0.5

#     r2 = r2_score(y_test, predictions)

#     print("\nModel Performance")
#     print("-" * 40)
#     print(f"MAE  : {mae:.2f}")
#     print(f"MSE  : {mse:.2f}")
#     print(f"RMSE : {rmse:.2f}")
#     print(f"R²   : {r2:.4f}")

#     return predictions


def evaluate_model(model, X_test, y_test):
    """
    Evaluate model performance and return metrics.
    """

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = mse ** 0.5

    r2 = r2_score(
        y_test,
        predictions
    )


    metrics = {

        "MAE": round(mae,2),

        "MSE": round(mse,2),

        "RMSE": round(rmse,2),

        "R2 Score": round(r2,4)

    }


    return metrics

def save_model(model, path="models/random_forest_model.pkl"):
    """
    Save trained model.
    """

    joblib.dump(model, path)

    print("\nModel saved successfully.")