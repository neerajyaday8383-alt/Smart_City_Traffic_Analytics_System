from src.data_loader import load_data
from src.preprocessing import (
    preprocess_data,
    split_features_target,
    split_train_test
)

# from src.model import (
#     train_model,
#     evaluate_model,
#     save_model
# )
from src.model import (
    train_model,
    evaluate_model,
    save_model,
    save_metrics
)

# Load dataset
df = load_data("data/traffic.csv")

# Preprocess
df = preprocess_data(df)

# Features
X, y = split_features_target(df)

# Split
X_train, X_test, y_train, y_test = split_train_test(X, y)

# Train
model = train_model(X_train, y_train)

# Evaluate
# predictions = evaluate_model(
#     model,
#     X_test,
#     y_test
# )

metrics = evaluate_model(
    model,
    X_test,
    y_test
)


print(metrics)


save_metrics(metrics)

# Save
save_model(model)