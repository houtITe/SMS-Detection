"""
evaluate_model.py

Starter script for evaluating the trained SMS Spam Detection model.

Responsibilities (to be implemented in later phases):
    1. Load the saved Scikit-learn pipeline from `models/`.
    2. Evaluate predictions on the held-out test dataset.
    3. Calculate Accuracy, Precision, Recall, and F1-score.
    4. Generate and save a confusion matrix visualization to `reports/`.
    5. Save evaluation metrics as a JSON file in `reports/`.
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# Base directories and output artifact paths
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

DEFAULT_MODEL_PATH = MODELS_DIR / "spam_pipeline_logistic_regression_balanced.joblib"
DEFAULT_TEST_DATA_PATH = REPORTS_DIR / "test_data.csv"
DEFAULT_METRICS_PATH = REPORTS_DIR / "metrics.json"
DEFAULT_CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
VALID_LABELS = {"ham", "spam"}


def ensure_output_paths_are_safe(
    output_paths: list[Path],
    allow_overwrite: bool,
) -> None:
    """Reject writes to existing evaluation artifacts unless explicitly allowed."""
    existing_paths = [path for path in output_paths if path.exists()]
    if existing_paths and not allow_overwrite:
        existing_path_names = ", ".join(str(path) for path in existing_paths)
        raise FileExistsError(
            "Refusing to overwrite existing evaluation artifact(s): "
            f"{existing_path_names}. Re-run with --allow-overwrite to replace them."
        )


def load_trained_model(model_path: Path):
    """Load the saved Scikit-learn pipeline, with a clear missing-file error."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    return joblib.load(model_path)


def load_test_data(test_data_path: Path) -> pd.DataFrame:
    """Load and validate the saved test messages and their true labels."""
    if not test_data_path.is_file():
        raise FileNotFoundError(f"Saved test data not found: {test_data_path}")

    dataframe = pd.read_csv(test_data_path)
    required_columns = {"label", "message"}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            "Test data must contain the columns 'label' and 'message'. "
            f"Missing: {', '.join(sorted(missing_columns))}"
        )
    if dataframe.empty:
        raise ValueError("The saved test dataset contains no rows.")
    if dataframe[["label", "message"]].isna().to_numpy().any():
        raise ValueError("The saved test dataset contains missing labels or messages.")

    invalid_labels = sorted(set(dataframe["label"]) - VALID_LABELS)
    if invalid_labels:
        raise ValueError(
            "Test labels must be 'ham' or 'spam'. "
            f"Invalid labels found: {invalid_labels}"
        )
    return dataframe


def compute_evaluation_metrics(y_true, y_pred) -> dict:
    """Calculate spam-focused scores and a detailed report for both classes."""
    matrix = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    report = classification_report(
        y_true,
        y_pred,
        labels=["ham", "spam"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label="spam", zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, pos_label="spam", zero_division=0)
        ),
        "f1_score": float(f1_score(y_true, y_pred, pos_label="spam", zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": ["ham", "spam"],
        "classification_report": report,
    }


def generate_confusion_matrix(
    y_true,
    y_pred,
    output_path: Path,
    allow_overwrite: bool = False,
) -> None:
    """Plot and save a labeled confusion matrix."""
    ensure_output_paths_are_safe([output_path], allow_overwrite)
    labels = ["ham", "spam"]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title="SMS Spam Confusion Matrix",
    )

    midpoint = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            color = "white" if matrix[row, column] > midpoint else "black"
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color=color,
            )

    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def save_metrics_json(
    metrics: dict,
    output_path: Path,
    allow_overwrite: bool = False,
) -> None:
    """Write evaluation metrics as readable JSON."""
    ensure_output_paths_are_safe([output_path], allow_overwrite)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=4)
        metrics_file.write("\n")


def evaluate_saved_model(
    model_path: Path = DEFAULT_MODEL_PATH,
    test_data_path: Path = DEFAULT_TEST_DATA_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    confusion_matrix_path: Path = DEFAULT_CONFUSION_MATRIX_PATH,
    allow_overwrite: bool = False,
) -> dict:
    """Evaluate the saved pipeline against the fixed saved test split."""
    ensure_output_paths_are_safe(
        [metrics_path, confusion_matrix_path],
        allow_overwrite,
    )

    model = load_trained_model(model_path)
    test_data = load_test_data(test_data_path)
    predictions = model.predict(test_data["message"])
    metrics = compute_evaluation_metrics(test_data["label"], predictions)

    save_metrics_json(metrics, metrics_path, allow_overwrite=allow_overwrite)
    generate_confusion_matrix(
        test_data["label"],
        predictions,
        confusion_matrix_path,
        allow_overwrite=allow_overwrite,
    )

    print("\nEvaluation results (spam is the positive class):")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1_score']:.4f}")
    print("\nConfusion matrix (rows=true, columns=predicted; labels=ham, spam):")
    for row in metrics["confusion_matrix"]:
        print(row)
    print("\nClassification report:")
    print(
        classification_report(
            test_data["label"],
            predictions,
            labels=["ham", "spam"],
            zero_division=0,
        )
    )
    print(f"Metrics saved to: {metrics_path}")
    print(f"Confusion matrix saved to: {confusion_matrix_path}")
    return metrics


def parse_arguments() -> argparse.Namespace:
    """Parse evaluation paths and the explicit artifact-overwrite opt-in."""
    argument_parser = argparse.ArgumentParser(
        description="Evaluate a saved SMS spam-detection pipeline."
    )
    argument_parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Saved pipeline to evaluate (default: active production model).",
    )
    argument_parser.add_argument(
        "--test-data-path",
        type=Path,
        default=DEFAULT_TEST_DATA_PATH,
        help="Reserved test CSV path.",
    )
    argument_parser.add_argument(
        "--metrics-path",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Output JSON path for evaluation metrics.",
    )
    argument_parser.add_argument(
        "--confusion-matrix-path",
        type=Path,
        default=DEFAULT_CONFUSION_MATRIX_PATH,
        help="Output PNG path for the confusion matrix.",
    )
    argument_parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Explicitly allow replacing existing metrics and confusion-matrix files.",
    )
    return argument_parser.parse_args()


def main() -> None:
    """Run evaluation without creating a new train/test split."""
    arguments = parse_arguments()
    evaluate_saved_model(
        model_path=arguments.model_path,
        test_data_path=arguments.test_data_path,
        metrics_path=arguments.metrics_path,
        confusion_matrix_path=arguments.confusion_matrix_path,
        allow_overwrite=arguments.allow_overwrite,
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"Evaluation failed: {error}")
        raise SystemExit(1) from error
