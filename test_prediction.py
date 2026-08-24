from src.predict import (
    load_model,
    predict_traffic
)

model = load_model()

prediction = predict_traffic(
    model=model,
    junction=2,
    year=2017,
    month=11,
    day=20,
    hour=18,
    minute=0,
    weekday=0
)

print("\nPredicted Vehicles :", round(prediction))