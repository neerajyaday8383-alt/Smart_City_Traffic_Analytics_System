import pandas as pd

df = pd.read_csv("data/traffic.csv")
print(df.shape)

"""
data_loader.py

Load and inspect the traffic dataset.
"""

import pandas as pd


def load_data(file_path):
    """
    Load dataset from CSV.
    """

    try:
        df = pd.read_csv(file_path)

        print("=" * 50)
        print("Dataset Loaded Successfully")
        print("=" * 50)

        return df

    except FileNotFoundError:
        print("Dataset not found!")

    except Exception as e:
        print("Error :", e)


def dataset_overview(df):
    """
    Display dataset overview.
    """

    print("\nShape :", df.shape)

    print("\nColumns\n")
    print(df.columns)

    print("\nData Types\n")
    print(df.dtypes)

    print("\nFirst Five Rows\n")
    print(df.head())


def missing_values(df):
    """
    Show missing values.
    """

    print("\nMissing Values\n")
    print(df.isnull().sum())


def statistics(df):
    """
    Show statistics.
    """

    print("\nStatistical Summary\n")
    print(df.describe(include="all"))