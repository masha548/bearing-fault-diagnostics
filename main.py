import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split


ZIP_PATH = Path("archive.zip")
OUTPUT_DIR = Path("analysis_outputs")
CSV_NAME = "feature_time_48k_2048_load_1.csv"
TARGET_COLUMN = "fault"
RUN_CROSS_VALIDATION = True

FEATURE_COLUMNS = [
    "max",
    "min",
    "mean",
    "sd",
    "rms",
    "skewness",
    "kurtosis",
    "crest",
    "form",
]

FAULT_DESCRIPTIONS = {
    "Normal_1": "Normal_1 - normal bearing condition",
    "Ball_007_1": "Ball_007_1 - ball fault, 0.007 inch",
    "Ball_014_1": "Ball_014_1 - ball fault, 0.014 inch",
    "Ball_021_1": "Ball_021_1 - ball fault, 0.021 inch",
    "IR_007_1": "IR_007_1 - inner race fault, 0.007 inch",
    "IR_014_1": "IR_014_1 - inner race fault, 0.014 inch",
    "IR_021_1": "IR_021_1 - inner race fault, 0.021 inch",
    "OR_007_6_1": "OR_007_6_1 - outer race fault, 0.007 inch",
    "OR_014_6_1": "OR_014_6_1 - outer race fault, 0.014 inch",
    "OR_021_6_1": "OR_021_6_1 - outer race fault, 0.021 inch",
}

MODEL = RandomForestClassifier(
    n_estimators=80,
    max_depth=None,
    min_samples_leaf=4,
    min_samples_split=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
FEATURE_DEFAULTS = {}


def resolve_zip_path() -> Path:
    if ZIP_PATH.exists():
        return ZIP_PATH

    zip_files = sorted(Path.cwd().glob("*.zip"))
    if len(zip_files) == 1:
        return zip_files[0]

    raise FileNotFoundError("Put archive.zip in the project folder next to main.py.")


def cleanup_output_dir():
    OUTPUT_DIR.mkdir(exist_ok=True)
    for file_path in OUTPUT_DIR.glob("*"):
        if file_path.is_file():
            file_path.unlink()


def load_data_from_zip(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path, "r") as archive:
        csv_file_name = CSV_NAME if CSV_NAME in archive.namelist() else None
        if csv_file_name is None:
            csv_candidates = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not csv_candidates:
                raise FileNotFoundError("No CSV file was found inside the ZIP archive.")
            csv_file_name = csv_candidates[0]

        with archive.open(csv_file_name) as csv_file:
            return pd.read_csv(csv_file)


def prepare_data(df: pd.DataFrame):
    model_df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna().copy()
    x = model_df[FEATURE_COLUMNS]
    y = model_df[TARGET_COLUMN]
    return train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)


def evaluate_model(x_train: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame, y_test: pd.Series):
    MODEL.fit(x_train, y_train)
    y_pred = MODEL.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    cv_accuracy = None

    if RUN_CROSS_VALIDATION:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        cv_scores = cross_val_score(MODEL, x_train, y_train, cv=cv, scoring="accuracy", n_jobs=1)
        cv_accuracy = float(cv_scores.mean())

    print()
    print("Bearing fault diagnostics")
    print("-" * 32)
    print(f"Samples: {len(x_train) + len(x_test)}")
    print(f"Features: {len(FEATURE_COLUMNS)}")
    print(f"Test accuracy: {accuracy:.4f}")
    if cv_accuracy is not None:
        print(f"Cross-validation accuracy: {cv_accuracy:.4f}")
    print()
    print("Classification report")
    print(classification_report(y_test, y_pred, zero_division=0))

    return y_pred, cv_accuracy


def plot_rms_diagnostics(df: pd.DataFrame):
    plot_df = df[[TARGET_COLUMN, "rms"]].dropna().reset_index(drop=True)
    plot_df["sample_index"] = plot_df.index
    fault_mask = plot_df[TARGET_COLUMN] != "Normal_1"

    plt.figure(figsize=(15, 7))
    plt.plot(plot_df["sample_index"], plot_df["rms"], color="#315f8c", linewidth=1.2, label="RMS")
    plt.scatter(
        plot_df.loc[fault_mask, "sample_index"],
        plot_df.loc[fault_mask, "rms"],
        color="#c92a2a",
        s=16,
        label="Fault samples",
        zorder=3,
    )
    plt.title("RMS vibration level by sample")
    plt.xlabel("Sample index")
    plt.ylabel("RMS")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("diagnostics.png", dpi=150)
    plt.savefig(OUTPUT_DIR / "diagnostics.png", dpi=150)
    plt.close()


def plot_class_balance(df: pd.DataFrame):
    plt.figure(figsize=(12, 5))
    order = sorted(df[TARGET_COLUMN].unique())
    sns.countplot(data=df, x=TARGET_COLUMN, hue=TARGET_COLUMN, order=order, palette="viridis", legend=False)
    plt.title("Class distribution")
    plt.xlabel("Fault class")
    plt.ylabel("Count")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_balance.png", dpi=150)
    plt.close()


def plot_confusion_matrix(y_test: pd.Series, y_pred):
    labels = sorted(y_test.unique())
    matrix = confusion_matrix(y_test, y_pred, labels=labels)

    plt.figure(figsize=(11, 8))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion matrix")
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


def plot_feature_importance():
    importance_df = (
        pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": MODEL.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=importance_df, x="importance", y="feature", hue="feature", palette="mako", legend=False)
    plt.title("Feature importance")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png", dpi=150)
    plt.close()


def save_summary(df: pd.DataFrame, y_test: pd.Series, y_pred, cv_accuracy: float | None):
    class_counts = df[TARGET_COLUMN].value_counts().sort_index()
    accuracy = float(accuracy_score(y_test, y_pred))
    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_balance_ratio": round(float(class_counts.min() / class_counts.max()), 4),
        "test_accuracy": round(accuracy, 4),
        "cross_validation_accuracy": round(float(cv_accuracy), 4) if cv_accuracy is not None else None,
        "model": "RandomForestClassifier",
        "model_params": {
            "n_estimators": MODEL.n_estimators,
            "max_depth": MODEL.max_depth,
            "min_samples_leaf": MODEL.min_samples_leaf,
            "min_samples_split": MODEL.min_samples_split,
            "max_features": MODEL.max_features,
        },
        "class_counts": class_counts.to_dict(),
    }

    with open(OUTPUT_DIR / "analysis_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    with open(OUTPUT_DIR / "analysis_report.txt", "w", encoding="utf-8") as file:
        file.write("Bearing fault diagnostics\n")
        file.write("=" * 50 + "\n\n")
        file.write(f"Test accuracy: {summary['test_accuracy']:.4f}\n")
        if summary["cross_validation_accuracy"] is not None:
            file.write(f"Cross-validation accuracy: {summary['cross_validation_accuracy']:.4f}\n")
        file.write(f"Model: {summary['model']}\n")
        file.write(f"Model params: {summary['model_params']}\n\n")
        file.write("Classification report:\n")
        file.write(classification_report(y_test, y_pred, zero_division=0))
        file.write("\nClasses:\n")
        for label, count in class_counts.items():
            file.write(f"{label}: {count}\n")


def build_feature_defaults(df: pd.DataFrame) -> dict:
    return {column: float(df[column].median()) for column in FEATURE_COLUMNS}


def get_prediction(sensor_data_dict: dict) -> str:
    values = FEATURE_DEFAULTS.copy()
    values.update(sensor_data_dict)
    sample_df = pd.DataFrame([values], columns=FEATURE_COLUMNS)
    predicted_fault = MODEL.predict(sample_df)[0]
    return FAULT_DESCRIPTIONS.get(predicted_fault, predicted_fault)


def main():
    global FEATURE_DEFAULTS

    sns.set_theme(style="whitegrid")
    cleanup_output_dir()

    df = load_data_from_zip(resolve_zip_path())
    FEATURE_DEFAULTS = build_feature_defaults(df)

    x_train, x_test, y_train, y_test = prepare_data(df)
    y_pred, cv_accuracy = evaluate_model(x_train, y_train, x_test, y_test)

    plot_rms_diagnostics(df)
    plot_class_balance(df)
    plot_confusion_matrix(y_test, y_pred)
    plot_feature_importance()
    save_summary(df, y_test, y_pred, cv_accuracy)

    print("Output files saved to analysis_outputs")
    print("Example prediction:", get_prediction(df[FEATURE_COLUMNS].iloc[0].to_dict()))


if __name__ == "__main__":
    main()
