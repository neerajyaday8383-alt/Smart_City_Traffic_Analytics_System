from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.visualization import (
    vehicle_distribution,
    junction_analysis,
    hourly_traffic,
    weekday_traffic,
    monthly_traffic,
    correlation_heatmap
)

df = load_data("data/traffic.csv")

df = preprocess_data(df)

vehicle_distribution(df)

junction_analysis(df)

hourly_traffic(df)

weekday_traffic(df)

monthly_traffic(df)

correlation_heatmap(df)

