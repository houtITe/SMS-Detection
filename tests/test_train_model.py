"""Safety tests for baseline model training and overwrite protection."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.naive_bayes import MultinomialNB

import train_model


def _write_synthetic_dataset(dataset_path: Path) -> None:
    rows = []
    for index in range(12):
        rows.append(
            {
                "label": "ham",
                "message": f"Hey friend let us meet for lunch #{index} tomorrow",
            }
        )
        rows.append(
            {
                "label": "spam",
                "message": f"FREE prize #{index} claim cash now call 0800123456",
            }
        )
    pd.DataFrame(rows).to_csv(dataset_path, index=False)


def test_default_paths_target_multinomial_nb_baseline_and_reports_subdir():
    assert train_model.DEFAULT_MODEL_PATH.name == "spam_pipeline.joblib"
    assert train_model.DEFAULT_METRICS_PATH.parent.name == "baseline_nb"
    assert train_model.DEFAULT_CONFUSION_MATRIX_PATH.parent.name == "baseline_nb"


def test_train_and_evaluate_refuses_to_overwrite_existing_artifacts(tmp_path: Path):
    dataset_path = tmp_path / "cleaned_sms.csv"
    model_path = tmp_path / "spam_pipeline.joblib"
    test_data_path = tmp_path / "test_data.csv"
    metrics_path = tmp_path / "baseline_nb" / "metrics.json"
    confusion_matrix_path = tmp_path / "baseline_nb" / "confusion_matrix.png"

    _write_synthetic_dataset(dataset_path)
    model_path.write_bytes(b"existing model")
    test_data_path.write_text("existing test split", encoding="utf-8")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text("existing metrics", encoding="utf-8")
    confusion_matrix_path.write_bytes(b"existing image")

    with pytest.raises(FileExistsError, match="--allow-overwrite"):
        train_model.train_and_evaluate(
            dataset_path=dataset_path,
            model_path=model_path,
            test_data_path=test_data_path,
            metrics_path=metrics_path,
            confusion_matrix_path=confusion_matrix_path,
        )

    assert model_path.read_bytes() == b"existing model"
    assert test_data_path.read_text(encoding="utf-8") == "existing test split"
    assert metrics_path.read_text(encoding="utf-8") == "existing metrics"
    assert confusion_matrix_path.read_bytes() == b"existing image"


def test_train_and_evaluate_trains_nb_and_verifies_existing_test_split(tmp_path: Path):
    dataset_path = tmp_path / "cleaned_sms.csv"
    model_path = tmp_path / "spam_pipeline.joblib"
    test_data_path = tmp_path / "test_data.csv"
    metrics_path = tmp_path / "baseline_nb" / "metrics.json"
    confusion_matrix_path = tmp_path / "baseline_nb" / "confusion_matrix.png"

    _write_synthetic_dataset(dataset_path)

    first_metrics = train_model.train_and_evaluate(
        dataset_path=dataset_path,
        model_path=model_path,
        test_data_path=test_data_path,
        metrics_path=metrics_path,
        confusion_matrix_path=confusion_matrix_path,
    )

    loaded_model = joblib.load(model_path)
    assert isinstance(loaded_model.named_steps["classifier"], MultinomialNB)
    assert metrics_path.is_file()
    assert confusion_matrix_path.is_file()
    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics["accuracy"] == pytest.approx(first_metrics["accuracy"])

    original_test_bytes = test_data_path.read_bytes()
    original_test_mtime = test_data_path.stat().st_mtime_ns

    second_metrics = train_model.train_and_evaluate(
        dataset_path=dataset_path,
        model_path=model_path,
        test_data_path=test_data_path,
        metrics_path=metrics_path,
        confusion_matrix_path=confusion_matrix_path,
        allow_overwrite=True,
    )

    assert test_data_path.read_bytes() == original_test_bytes
    assert test_data_path.stat().st_mtime_ns == original_test_mtime
    assert second_metrics["accuracy"] == pytest.approx(first_metrics["accuracy"])


def test_train_and_evaluate_rejects_mismatched_test_split_even_with_overwrite(
    tmp_path: Path,
):
    dataset_path = tmp_path / "cleaned_sms.csv"
    model_path = tmp_path / "spam_pipeline.joblib"
    test_data_path = tmp_path / "test_data.csv"
    metrics_path = tmp_path / "baseline_nb" / "metrics.json"
    confusion_matrix_path = tmp_path / "baseline_nb" / "confusion_matrix.png"

    _write_synthetic_dataset(dataset_path)
    model_path.write_bytes(b"protected model")
    test_data_path.write_text("label,message\nham,wrong row\n", encoding="utf-8")

    with pytest.raises(ValueError, match="does not match"):
        train_model.train_and_evaluate(
            dataset_path=dataset_path,
            model_path=model_path,
            test_data_path=test_data_path,
            metrics_path=metrics_path,
            confusion_matrix_path=confusion_matrix_path,
            allow_overwrite=True,
        )

    assert model_path.read_bytes() == b"protected model"
    assert (
        test_data_path.read_text(encoding="utf-8")
        == "label,message\nham,wrong row\n"
    )


def test_cli_accepts_allow_overwrite_flag(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_model.py", "--allow-overwrite"],
    )

    arguments = train_model.parse_arguments()
    assert arguments.allow_overwrite is True
