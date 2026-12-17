"""
Explore and clean the SMS Spam dataset.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_DATASET_PATH = DATA_DIR / "SMSSpamCollection"
EXISTING_DATASET_PATH = DATA_DIR / "sms+spam+collection" / "SMSSpamCollection"
CLEANED_DATASET_PATH = DATA_DIR / "cleaned_sms.csv"
CLASS_DISTRIBUTION_PATH = BASE_DIR / "reports" / "class_distribution.png"


def load_dataset(file_path: Path) -> pd.DataFrame:
    """Load a tab-separated SMS dataset with the expected column names."""
    if not file_path.is_file():
        raise FileNotFoundError(f"SMS dataset not found: {file_path}")

    return pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=["label", "message"],
    )


def inspect_columns_and_labels(dataframe: pd.DataFrame) -> None:
    """Display a sample of the dataset and its dimensions."""
    print("\nFirst 5 rows:")
    print(dataframe.head())
    print(f"\nDataset shape: {dataframe.shape}")


def check_missing_and_duplicates(dataframe: pd.DataFrame) -> None:
    """Display missing values and duplicate row counts."""
    print("\nMissing values by column:")
    print(dataframe.isnull().sum())
    print(f"\nDuplicate rows: {dataframe.duplicated().sum()}")


def display_basic_statistics(dataframe: pd.DataFrame) -> None:
    """Display the number of records in each label class."""
    print("\nClass distribution before cleaning:")
    print(dataframe["label"].value_counts(dropna=False))


def clean_dataset(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove missing rows, duplicate rows, and labels other than ham or spam."""
    rows_before = len(dataframe)
    without_missing = dataframe.dropna()
    missing_rows_removed = rows_before - len(without_missing)

    without_duplicates = without_missing.drop_duplicates()
    duplicate_rows_removed = len(without_missing) - len(without_duplicates)

    cleaned = without_duplicates.loc[
        without_duplicates["label"].isin(["ham", "spam"])
    ].copy()
    invalid_labels_removed = len(without_duplicates) - len(cleaned)

    cleaned = cleaned.reset_index(drop=True)
    rows_removed = {
        "missing": missing_rows_removed,
        "duplicates": duplicate_rows_removed,
        "invalid_labels": invalid_labels_removed,
    }
    return cleaned, rows_removed


def save_class_distribution(dataframe: pd.DataFrame, output_path: Path) -> None:
    """Save a bar chart showing the cleaned ham and spam counts."""
    distribution = dataframe["label"].value_counts().reindex(
        ["ham", "spam"], fill_value=0
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    axis.bar(distribution.index, distribution.values, color=["steelblue", "tomato"])
    axis.set_title("SMS Class Distribution")
    axis.set_xlabel("Label")
    axis.set_ylabel("Number of messages")
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def main() -> None:
    """Explore the source dataset, clean it, and save the requested outputs."""
    dataset_path = DEFAULT_DATASET_PATH
    if not dataset_path.is_file() and EXISTING_DATASET_PATH.is_file():
        dataset_path = EXISTING_DATASET_PATH
        print(
            "The requested data/SMSSpamCollection path was not found. "
            f"Using the existing dataset at: {dataset_path}"
        )

    print("SMS Spam Detection - Data Exploration")
    print(f"Source dataset: {dataset_path}")
    dataframe = load_dataset(dataset_path)

    inspect_columns_and_labels(dataframe)
    check_missing_and_duplicates(dataframe)
    display_basic_statistics(dataframe)

    cleaned_dataframe, rows_removed = clean_dataset(dataframe)
    CLEANED_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_dataframe.to_csv(CLEANED_DATASET_PATH, index=False)
    save_class_distribution(cleaned_dataframe, CLASS_DISTRIBUTION_PATH)

    print("\nExecution summary:")
    print(f"Rows loaded: {len(dataframe)}")
    print(f"Rows removed for missing values: {rows_removed['missing']}")
    print(f"Duplicate rows removed: {rows_removed['duplicates']}")
    print(f"Rows removed for invalid labels: {rows_removed['invalid_labels']}")
    print(f"Cleaned rows saved: {len(cleaned_dataframe)}")
    print("Cleaned class distribution:")
    print(
        cleaned_dataframe["label"]
        .value_counts()
        .reindex(["ham", "spam"], fill_value=0)
    )
    print(f"Cleaned dataset: {CLEANED_DATASET_PATH}")
    print(f"Class distribution chart: {CLASS_DISTRIBUTION_PATH}")


if __name__ == "__main__":
    main()
