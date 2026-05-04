import os
import json
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

# -----------------------------
# Load Data
# -----------------------------
data_path = os.path.join("..", "data", "training_data.csv")
df = pd.read_csv(data_path)

X = df.drop("job_completion_min", axis=1)
y = df["job_completion_min"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Load Best Params from Task 2
# -----------------------------
params_path = os.path.join("..", "results", "step2_s2.json")

with open(params_path, "r") as f:
    tuning_results = json.load(f)

best_params = tuning_results["best_params"]

# -----------------------------
# MLflow Setup
# -----------------------------
mlflow.set_experiment("gpuforge-job-completion-min")

# -----------------------------
# Train & Log Model
# -----------------------------
with mlflow.start_run(run_name="model-registration") as run:

    model = GradientBoostingRegressor(
        n_estimators=best_params["n_estimators"],
        learning_rate=best_params["learning_rate"],
        max_depth=best_params["max_depth"],
        random_state=42
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)

    # Log params + metric
    mlflow.log_params(best_params)
    mlflow.log_metric("mae", mae)

    # Log model
    mlflow.sklearn.log_model(model, "model")

    run_id = run.info.run_id

    # -----------------------------
    # Register Model
    # -----------------------------
    model_uri = f"runs:/{run_id}/model"

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name="gpuforge-job-completion-min-predictor"
    )

    version = registered_model.version

# -----------------------------
# Save JSON Output
# -----------------------------
output = {
    "registered_model_name": "gpuforge-job-completion-min-predictor",
    "version": version,
    "run_id": run_id,
    "source_metric": "mae",
    "source_metric_value": mae
}

output_path = os.path.join("..", "results", "step3_s6.json")

with open(output_path, "w") as f:
    json.dump(output, f, indent=4)

print("✅ Task 3 completed. Model registered successfully.")