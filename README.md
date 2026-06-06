# Bearing Fault Diagnostics

This project detects bearing faults using vibration features from the CWRU bearing dataset. The model works with precomputed time-domain signal statistics and classifies the bearing condition as normal operation, ball fault, inner race fault, or outer race fault.

## Project Files

- `main.py` - training, evaluation, visualization, and prediction script.
- `archive.zip` - dataset archive with `feature_time_48k_2048_load_1.csv`.
- `requirements.txt` - Python dependencies.
- `analysis_outputs/` - reports and plots created after running the script.

## Features

The classifier uses nine vibration features:

- `max`
- `min`
- `mean`
- `sd`
- `rms`
- `skewness`
- `kurtosis`
- `crest`
- `form`

The `rms` feature shows the overall vibration energy. The `crest` feature describes peak behavior in the signal. Both are useful for bearing diagnostics because damaged bearings usually produce stronger and less stable vibration patterns.

## Model

The project uses `RandomForestClassifier`. This model is a good fit for tabular diagnostic data because it is stable, handles nonlinear relationships, and provides feature importance values that are easy to explain.

Current model parameters:

```text
n_estimators = 80
max_features = sqrt
min_samples_leaf = 4
min_samples_split = 2
class_weight = balanced
```

## Installation

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run

```powershell
python main.py
```

The script prints accuracy metrics and a classification report. It also creates the `analysis_outputs` folder with:

- `analysis_report.txt`
- `analysis_summary.json`
- `diagnostics.png`
- `class_balance.png`
- `confusion_matrix.png`
- `feature_importance.png`
- `feature_importance.csv`

## Result

On the test split, the model reaches about `0.95` accuracy. This means the classifier correctly recognizes most bearing states in the prepared dataset.

Example output:

```text
Test accuracy: 0.9478
Cross-validation accuracy: 0.9663
```

## Prediction Function

The script includes `get_prediction(sensor_data_dict)`, which accepts a dictionary with vibration features and returns a readable fault description.

Example:

```python
sensor_data = {
    "max": 0.36,
    "min": -0.42,
    "mean": 0.018,
    "sd": 0.123,
    "rms": 0.124,
    "skewness": -0.119,
    "kurtosis": -0.042,
    "crest": 2.90,
    "form": 6.95,
}

print(get_prediction(sensor_data))
```

## Dataset Note

The dataset is based on bearing vibration measurements commonly used for fault diagnosis experiments. The archive is included so the project can be launched without downloading extra files.
