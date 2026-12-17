"""Validate additional SMS records without changing the CSV file."""

import argparse
import csv
import unicodedata
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = (
    BASE_DIR / "data" / "additional" / "additional_sms_template.csv"
)

REQUIRED_COLUMNS = {
    "record_id",
    "message",
    "label",
    "category",
    "source",
    "collected_at",
    "is_synthetic",
    "review_status",
    "label_rationale",
}
VALID_LABELS = {"ham", "spam", "needs_review"}
VALID_REVIEW_STATUSES = {"pending", "approved", "rejected"}
VALID_SYNTHETIC_VALUES = {"true", "false"}


def get_cell_value(row: dict[str | None, str | None], column: str) -> str:
    """Return a CSV cell as text, using an empty string for missing cells."""
    value = row.get(column)
    return value if value is not None else ""


def normalize_message_for_duplicate_check(message: str) -> str:
    """Normalize text for duplicate detection without changing stored text."""
    normalized_message = unicodedata.normalize("NFKC", message)
    return " ".join(normalized_message.casefold().split())


def validate_additional_dataset(dataset_path: Path) -> tuple[int, list[str]]:
    """Return the record count and all validation errors for a CSV file."""
    if not dataset_path.is_file():
        return 0, [f"Dataset file not found: {dataset_path}"]

    errors: list[str] = []
    record_count = 0
    seen_record_ids: dict[str, int] = {}
    seen_messages: dict[str, int] = {}

    try:
        with dataset_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None:
                return 0, ["CSV file is empty and has no header row."]

            header_names = reader.fieldnames
            if any(not name for name in header_names):
                errors.append("CSV header contains an empty column name.")

            duplicate_headers = sorted(
                {
                    name
                    for name in header_names
                    if name and header_names.count(name) > 1
                }
            )
            for column_name in duplicate_headers:
                errors.append(f"CSV header contains duplicate column '{column_name}'.")

            missing_columns = sorted(REQUIRED_COLUMNS.difference(header_names))
            if missing_columns:
                errors.append(
                    "Missing required columns: " + ", ".join(missing_columns)
                )

            for row_number, row in enumerate(reader, start=2):
                record_count += 1

                if None in row:
                    errors.append(
                        f"Row {row_number}: contains more values than the header."
                    )

                if "record_id" in header_names:
                    record_id = get_cell_value(row, "record_id")
                    normalized_record_id = record_id.strip().casefold()
                    if not normalized_record_id:
                        errors.append(f"Row {row_number}: record_id is empty.")
                    elif normalized_record_id in seen_record_ids:
                        first_row = seen_record_ids[normalized_record_id]
                        errors.append(
                            f"Row {row_number}: duplicate record_id; "
                            f"first seen on row {first_row}."
                        )
                    else:
                        seen_record_ids[normalized_record_id] = row_number

                if "message" in header_names:
                    message = get_cell_value(row, "message")
                    if not message.strip():
                        errors.append(f"Row {row_number}: message is empty.")
                    else:
                        normalized_message = (
                            normalize_message_for_duplicate_check(message)
                        )
                        if normalized_message in seen_messages:
                            first_row = seen_messages[normalized_message]
                            errors.append(
                                f"Row {row_number}: duplicate message; "
                                f"first seen on row {first_row}."
                            )
                        else:
                            seen_messages[normalized_message] = row_number

                if "label" in header_names:
                    label = get_cell_value(row, "label")
                    if label not in VALID_LABELS:
                        errors.append(
                            f"Row {row_number}: invalid label {label!r}; "
                            f"expected one of {', '.join(sorted(VALID_LABELS))}."
                        )

                if "review_status" in header_names:
                    review_status = get_cell_value(row, "review_status")
                    if review_status not in VALID_REVIEW_STATUSES:
                        errors.append(
                            f"Row {row_number}: invalid review_status "
                            f"{review_status!r}; expected one of "
                            f"{', '.join(sorted(VALID_REVIEW_STATUSES))}."
                        )

                source = get_cell_value(row, "source").strip()
                if "source" in header_names and not source:
                    errors.append(f"Row {row_number}: source is missing.")

                if "is_synthetic" in header_names:
                    synthetic_value = get_cell_value(row, "is_synthetic")
                    if synthetic_value not in VALID_SYNTHETIC_VALUES:
                        errors.append(
                            f"Row {row_number}: invalid is_synthetic value "
                            f"{synthetic_value!r}; expected 'true' or 'false'."
                        )
                    elif synthetic_value == "true":
                        if not source.casefold().startswith("synthetic:"):
                            errors.append(
                                f"Row {row_number}: synthetic records must have "
                                "a source beginning with 'synthetic:'."
                            )
                        elif not source.partition(":")[2].strip():
                            errors.append(
                                f"Row {row_number}: synthetic source must name "
                                "the generation method after 'synthetic:'."
                            )
                    elif source.casefold().startswith("synthetic:"):
                        errors.append(
                            f"Row {row_number}: source identifies synthetic data "
                            "but is_synthetic is not 'true'."
                        )

    except (OSError, UnicodeDecodeError, csv.Error) as error:
        errors.append(f"Could not read CSV file: {error}")

    return record_count, errors


def main() -> int:
    """Run validation and return a process status code."""
    argument_parser = argparse.ArgumentParser(
        description="Validate an additional SMS dataset without modifying it."
    )
    argument_parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="CSV file to validate (defaults to the additional SMS template).",
    )
    arguments = argument_parser.parse_args()

    record_count, errors = validate_additional_dataset(arguments.csv_path)
    if errors:
        print(
            f"Validation failed: {len(errors)} issue(s) in "
            f"{record_count} record(s)."
        )
        for error in errors:
            print(f"ERROR: {error}")
        return 1

    print(
        f"Validation passed: {record_count} record(s); "
        "no issues found."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
