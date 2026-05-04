import os
import json
import random
import mlflow
import mlflow.sklearn
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, KFold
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
# MLflow Setup
# -----------------------------
mlflow.set_experiment("gpuforge-job-completion-min")

models_dir = os.path.join("..", "models")
os.makedirs(models_dir, exist_ok=True)

# -----------------------------
# Parameter Grid
# -----------------------------
param_grid = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [3, 5, 7]
}

# Create random combinations
all_combinations = []
for n in param_grid["n_estimators"]:
    for lr in param_grid["learning_rate"]:
        for md in param_grid["max_depth"]:
            all_combinations.append({
                "n_estimators": n,
                "learning_rate": lr,
                "max_depth": md
            })

# Shuffle for random search
random.seed(42)
random.shuffle(all_combinations)

# You can limit trials (optional but good)
trials = all_combinations[:10]   # random 10 trials

kf = KFold(n_splits=3, shuffle=True, random_state=42)

best_mae = float("inf")
best_params = {}

# -----------------------------
# Parent Run
# -----------------------------
with mlflow.start_run(run_name="tuning-gpuforge"):

    for i, params in enumerate(trials):

        with mlflow.start_run(run_name=f"trial_{i}", nested=True):

            mlflow.log_params(params)

            cv_mae_scores = []

            # Cross Validation
            for train_idx, val_idx in kf.split(X_train):

                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

                model = GradientBoostingRegressor(
                    n_estimators=params["n_estimators"],
                    learning_rate=params["learning_rate"],
                    max_depth=params["max_depth"],
                    random_state=42
                )

                model.fit(X_tr, y_tr)
                y_pred = model.predict(X_val)

                mae = mean_absolute_error(y_val, y_pred)
                cv_mae_scores.append(mae)

            avg_mae = np.mean(cv_mae_scores)

            mlflow.log_metric("cv_mae", avg_mae)

            # Track best
            if avg_mae < best_mae:
                best_mae = avg_mae
                best_params = params

# -----------------------------
# Train Best Model on Full Train Set
# -----------------------------
best_model = GradientBoostingRegressor(
    n_estimators=best_params["n_estimators"],
    learning_rate=best_params["learning_rate"],
    max_depth=best_params["max_depth"],
    random_state=42
)

best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

final_mae = mean_absolute_error(y_test, y_pred)

best_model_path = os.path.join(models_dir, "best_tuned_model.pkl")
joblib.dump(best_model, best_model_path)

# -----------------------------
# Save JSON Output
# -----------------------------
output = {
    "search_type": "random",
    "n_folds": 3,
    "total_trials": len(trials),
    "best_params": best_params,
    "best_mae": final_mae,
    "best_cv_mae": best_mae,
    "parent_run_name": "tuning-gpuforge",
    "model_path": best_model_path
}

output_path = os.path.join("..", "results", "step2_s2.json")

with open(output_path, "w") as f:
    json.dump(output, f, indent=4)

print("Task 2 completed. Results saved to step2_s2.json")
