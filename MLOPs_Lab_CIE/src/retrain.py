import os
import json
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

# -----------------------------
# Load Original Data
# -----------------------------
train_path = os.path.join("..", "data", "training_data.csv")
new_path = os.path.join("..", "data", "new_data.csv")
models_dir = os.path.join("..", "models")
os.makedirs(models_dir, exist_ok=True)

df_train = pd.read_csv(train_path)
df_new = pd.read_csv(new_path)

# Row counts
original_rows = len(df_train)
new_rows = len(df_new)

# -----------------------------
# Train/Test Split (ONLY on original data)
# -----------------------------
X = df_train.drop("job_completion_min", axis=1)
y = df_train["job_completion_min"]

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
# Champion Model (trained only on original train set)
# -----------------------------
champion_model = GradientBoostingRegressor(
    n_estimators=best_params["n_estimators"],
    learning_rate=best_params["learning_rate"],
    max_depth=best_params["max_depth"],
    random_state=42
)

champion_model.fit(X_train, y_train)
champion_pred = champion_model.predict(X_test)
champion_mae = mean_absolute_error(y_test, champion_pred)

# -----------------------------
# Combine Data
# -----------------------------
df_combined = pd.concat([df_train, df_new], ignore_index=True)
combined_rows = len(df_combined)

X_combined = df_combined.drop("job_completion_min", axis=1)
y_combined = df_combined["job_completion_min"]

# -----------------------------
# Retrain Model (on full combined data)
# -----------------------------
retrained_model = GradientBoostingRegressor(
    n_estimators=best_params["n_estimators"],
    learning_rate=best_params["learning_rate"],
    max_depth=best_params["max_depth"],
    random_state=42
)

retrained_model.fit(X_combined, y_combined)

retrained_model_path = os.path.join(models_dir, "retrained_model.pkl")
joblib.dump(retrained_model, retrained_model_path)

# Evaluate on SAME test set
retrained_pred = retrained_model.predict(X_test)
retrained_mae = mean_absolute_error(y_test, retrained_pred)

# -----------------------------
# Compare & Decide Promotion
# -----------------------------
improvement = champion_mae - retrained_mae

if improvement > 0:
    action = "promoted"
else:
    action = "kept_champion"

# -----------------------------
# Save JSON Output
# -----------------------------
output = {
    "original_data_rows": original_rows,
    "new_data_rows": new_rows,
    "combined_data_rows": combined_rows,
    "champion_mae": champion_mae,
    "retrained_mae": retrained_mae,
    "improvement": improvement,
    "min_improvement_threshold": 0,
    "action": action,
    "comparison_metric": "mae",
    "model_path": retrained_model_path
}

output_path = os.path.join("..", "results", "step4_s8.json")

with open(output_path, "w") as f:
    json.dump(output, f, indent=4)

print("Task 4 completed. Retraining decision saved.")
