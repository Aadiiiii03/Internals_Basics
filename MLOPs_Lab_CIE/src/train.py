import os
import json
import mlflow
import mlflow.sklearn
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# Load Data
# -----------------------------
data_path = os.path.join("..", "data", "training_data.csv")
df = pd.read_csv(data_path)

X = df.drop("job_completion_min", axis=1)
y = df["job_completion_min"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# MLflow Setup
# -----------------------------
mlflow.set_experiment("gpuforge-job-completion-min")

models_dir = os.path.join("..", "models")
os.makedirs(models_dir, exist_ok=True)

results = []

models = {
    "LinearRegression": LinearRegression(),
    "GradientBoosting": GradientBoostingRegressor(random_state=42)
}

best_mae = float("inf")
best_model_name = ""

# -----------------------------
# Training Loop
# -----------------------------
for name, model in models.items():

    with mlflow.start_run(run_name=name):

        # Set tag
        mlflow.set_tag("domain", "gpu_slicing___ai_infra")

        # Log params
        mlflow.log_params(model.get_params())

        # Train
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)

        # Metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred, squared=False)
        r2 = r2_score(y_test, y_pred)

        # Log metrics
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)

        # Save model in the repository models folder
        model_path = os.path.join(models_dir, f"{name}.pkl")
        joblib.dump(model, model_path)
        mlflow.log_param("saved_model_path", model_path)

        # Save results
        results.append({
            "name": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "model_path": model_path
        })

        # Track best model
        if mae < best_mae:
            best_mae = mae
            best_model_name = name

# -----------------------------
# Save JSON Output
# -----------------------------
output = {
    "experiment_name": "gpuforge-job-completion-min",
    "models": results,
    "best_model": best_model_name,
    "best_metric_name": "mae",
    "best_metric_value": best_mae
}

output_path = os.path.join("..", "results", "step1_s1.json")

with open(output_path, "w") as f:
    json.dump(output, f, indent=4)

print("Task 1 completed. Results saved to step1_s1.json")
