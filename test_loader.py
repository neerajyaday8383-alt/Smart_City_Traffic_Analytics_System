from src.data_loader import (
    load_data,
    dataset_overview,
    missing_values,
    statistics
)

df = load_data("data/traffic.csv")

dataset_overview(df)

missing_values(df)

statistics(df)