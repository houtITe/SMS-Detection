"""Train the SMS spam classifier and save its fixed test split."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from evaluate_model import ensure_output_paths_are_safe, evaluate_saved_model


# Base directories and artifact paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
BASELINE_REPORTS_DIR = REPORTS_DIR / "baseline_nb"
DEFAULT_DATASET_PATH = DATA_DIR / "cleaned_sms.csv"
DEFAULT_MODEL_PATH = MODELS_DIR / "spam_pipeline.joblib"
DEFAULT_TEST_DATA_PATH = REPORTS_DIR / "test_data.csv"
DEFAULT_METRICS_PATH = BASELINE_REPORTS_DIR / "metrics.json"
DEFAULT_CONFUSION_MATRIX_PATH = BASELINE_REPORTS_DIR / "confusion_matrix.png"

REQUIRED_COLUMNS = {"label", "message"}
VALID_LABELS = {"ham", "spam"}


def prepare_data(file_path: Path) -> pd.DataFrame:
    """Load the cleaned CSV and reject missing fields or invalid labels."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {file_path}")

    dataframe = pd.read_csv(file_path)
    missing_columns = REQUIRED_COLUMNS.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            "Dataset must contain the columns 'label' and 'message'. "
            f"Missing: {', '.join(sorted(missing_columns))}"
        )
    if dataframe.empty:
        raise ValueError("The cleaned dataset contains no rows.")

    missing_rows = dataframe[["label", "message"]].isna().any(axis=1)
    if missing_rows.any():
        raise ValueError(
            "The cleaned dataset contains "
            f"{int(missing_rows.sum())} rows with missing labels or messages."
        )

    invalid_labels = [
        label for label in pd.unique(dataframe["label"]) if label not in VALID_LABELS
    ]
    if invalid_labels:
        raise ValueError(
            "Labels must be 'ham' or 'spam'. "
            f"Invalid labels found: {invalid_labels}"
        )

    blank_messages = dataframe["message"].astype(str).str.strip().eq("")
    if blank_messages.any():
        raise ValueError(
            "The cleaned dataset contains "
            f"{int(blank_messages.sum())} blank messages."
        )

    return dataframe[["message", "label"]]


def split_train_test(
    features: pd.Series, labels: pd.Series
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Create reproducible 80/20 splits while preserving label proportions."""
    return train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )


def build_pipeline() -> Pipeline:
    """Build the vectorizer and classifier as one leakage-safe pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=1,
                ),
            ),
            ("classifier", MultinomialNB()),
        ]
    )


def save_model(
    pipeline: Pipeline,
    output_path: Path,
    allow_overwrite: bool = False,
) -> None:
    """Persist the fitted pipeline, refusing to overwrite without opt-in."""
    ensure_output_paths_are_safe([output_path], allow_overwrite)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)


def verify_or_save_test_split(
    test_data: pd.DataFrame,
    test_data_path: Path,
) -> bool:
    """Verify an existing test split matches or write it if absent.

    Returns True when a new test split file is written, False when verified.
    """
    if test_data_path.exists():
        if not test_data_path.is_file():
            raise ValueError(f"Saved test split path is not a file: {test_data_path}")
        saved_test_data = pd.read_csv(test_data_path)
        if list(saved_test_data.columns) != ["label", "message"]:
            raise ValueError(
                "Saved test split must have exactly the 'label' and 'message' columns."
            )
        if not saved_test_data.equals(test_data):
            raise ValueError(
                f"The reconstructed split does not match {test_data_path}. "
                "Refusing to overwrite or proceed."
            )
        return False

    test_data_path.parent.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(test_data_path, index=False)
    return True


def train_and_evaluate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    test_data_path: Path = DEFAULT_TEST_DATA_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    confusion_matrix_path: Path = DEFAULT_CONFUSION_MATRIX_PATH,
    allow_overwrite: bool = False,
) -> dict:
    """Train MultinomialNB on the training split and evaluate it safely."""
    ensure_output_paths_are_safe(
        [model_path, metrics_path, confusion_matrix_path],
        allow_overwrite,
    )

    dataframe = prepare_data(dataset_path)
    features = dataframe["message"]
    labels = dataframe["label"]

    # Split before fitting so no test message contributes to the learned vocabulary.
    x_train, x_test, y_train, y_test = split_train_test(features, labels)

    test_data = pd.DataFrame(
        {
            "label": y_test.to_numpy(),
            "message": x_test.to_numpy(),
        }
    )
    wrote_test_split = verify_or_save_test_split(test_data, test_data_path)

    pipeline = build_pipeline()
    # Pipeline.fit trains both TF-IDF and Naive Bayes using training data only.
    pipeline.fit(x_train, y_train)
    save_model(pipeline, model_path, allow_overwrite=allow_overwrite)

    print("SMS Spam Detection - Model Training")
    print(f"Training messages: {len(x_train)}")
    print(f"Testing messages: {len(x_test)}")
    print(f"Trained model saved to: {model_path}")
    if wrote_test_split:
        print(f"Fixed test split saved to: {test_data_path}")
    else:
        print(f"Verified existing fixed test split: {test_data_path}")

    return evaluate_saved_model(
        model_path=model_path,
        test_data_path=test_data_path,
        metrics_path=metrics_path,
        confusion_matrix_path=confusion_matrix_path,
        allow_overwrite=allow_overwrite,
    )


def parse_arguments() -> argparse.Namespace:
    """Parse training paths and the explicit artifact-overwrite opt-in."""
    argument_parser = argparse.ArgumentParser(
        description="Train the baseline MultinomialNB SMS spam classifier."
    )
    argument_parser.add_argument(
        "--dataset-path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Cleaned SMS CSV dataset path.",
    )
    argument_parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for the baseline MultinomialNB pipeline.",
    )
    argument_parser.add_argument(
        "--test-data-path",
        type=Path,
        default=DEFAULT_TEST_DATA_PATH,
        help="Fixed test split CSV path (verified if already present).",
    )
    argument_parser.add_argument(
        "--metrics-path",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Output JSON path for baseline MultinomialNB evaluation metrics.",
    )
    argument_parser.add_argument(
        "--confusion-matrix-path",
        type=Path,
        default=DEFAULT_CONFUSION_MATRIX_PATH,
        help="Output PNG path for the baseline MultinomialNB confusion matrix.",
    )
    argument_parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Explicitly allow replacing existing model and baseline report artifacts.",
    )
    return argument_parser.parse_args()


def main() -> None:
    """Run guarded baseline training and evaluation."""
    arguments = parse_arguments()
    train_and_evaluate(
        dataset_path=arguments.dataset_path,
        model_path=arguments.model_path,
        test_data_path=arguments.test_data_path,
        metrics_path=arguments.metrics_path,
        confusion_matrix_path=arguments.confusion_matrix_path,
        allow_overwrite=arguments.allow_overwrite,
    )


if __name__ == "__main__":
    try:
        main()
    except (FileExistsError, FileNotFoundError, ValueError, OSError) as error:
        print(f"Training failed: {error}")
        raise SystemExit(1) from error
