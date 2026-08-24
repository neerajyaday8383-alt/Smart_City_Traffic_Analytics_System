from src.data_loader import load_data
from src.preprocessing import (
    preprocess_data,
    split_features_target,
    split_train_test
)

# Load data
df = load_data("data/traffic.csv")

# Preprocess
df = preprocess_data(df)

print("\nProcessed Dataset\n")
print(df.head())

# Features & Target
X, y = split_features_target(df)

print("\nFeatures Shape :", X.shape)
print("Target Shape :", y.shape)

# Split
X_train, X_test, y_train, y_test = split_train_test(X, y)

print("\nTraining :", X_train.shape)
print("Testing :", X_test.shape)