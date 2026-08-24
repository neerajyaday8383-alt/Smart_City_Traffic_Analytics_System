"""
preprocessing.py

This module is responsible for:

1. Converting DateTime column
2. Extracting date & time features
3. Dropping unnecessary columns
4. Preparing Features and Target
5. Train-Test Split
"""

import pandas as pd
from sklearn.model_selection import train_test_split


def preprocess_data(df):
    """
    Clean and prepare the dataset.
    """

    # Create copy
    df = df.copy()

    # Convert DateTime column into datetime format
    df["DateTime"] = pd.to_datetime(df["DateTime"])

    # Extract useful features
    df["Year"] = df["DateTime"].dt.year
    df["Month"] = df["DateTime"].dt.month
    df["Day"] = df["DateTime"].dt.day
    df["Hour"] = df["DateTime"].dt.hour
    df["Minute"] = df["DateTime"].dt.minute
    df["Weekday"] = df["DateTime"].dt.dayofweek

    # Remove unnecessary columns
    df.drop(columns=["DateTime", "ID"], inplace=True)

    return df


def split_features_target(df):
    """
    Separate independent and dependent variables.
    """

    X = df.drop("Vehicles", axis=1)
    y = df["Vehicles"]

    return X, y


def split_train_test(X, y, test_size=0.2, random_state=42):
    """
    Split dataset into training and testing.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test