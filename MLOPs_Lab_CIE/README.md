# MLOps Lab CIE

## Overview

This repository contains an end-to-end MLOps lab project for model training, hyperparameter tuning, registration, and retraining using MLflow.

The project is organized for a machine learning workflow that:
- uses provided datasets in `data/`
- trains a model with tracking in `src/train.py`
- performs hyperparameter tuning in `src/tune.py`
- registers the best model in `src/register_model.py`
- supports a retraining pipeline in `src/retrain.py`

## Project Structure

- `data/`
  - `training_data.csv` — provided training dataset
  - `new_data.csv` — provided new data used for retraining or inference experiments
- `src/`
  - `train.py` — model training script with MLflow tracking
  - `tune.py` — hyperparameter tuning workflow
  - `register_model.py` — model registration process in MLflow
  - `retrain.py` — retraining pipeline for updated data
  - `mlruns/` — MLflow experiment tracking artifacts and metadata
- `models/` — saved or registered model artifacts
- `results/` — output JSON files from lab tasks
- `requirements.txt` — Python dependencies for the project

## Setup

1. Create a Python virtual environment:

```bash
python -m venv venv
```

2. Activate the virtual environment:

- Windows:
  ```bash
  venv\Scripts\activate
  ```

3. Install project dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Train the model

```bash
python src/train.py
```

### Run hyperparameter tuning

```bash
python src/tune.py
```

### Register the best model

```bash
python src/register_model.py
```

### Retrain with new data

```bash
python src/retrain.py
```

## Notes

- `src/mlruns/` stores MLflow experiment metadata and metrics.
- `results/` includes JSON outputs for lab tasks and analysis.
- `models/` is the location for model artifacts and versioned saved models.

## Contact

- Email: `adityakumar.ai23@bmsce.ac.in`
- GitHub: `Aadiiiii03`

## License

This project is provided for academic use and lab demonstration.
