"""Safety tests for the saved-model evaluation utility."""

import sys
from pathlib import Path

import pytest

import evaluate_model


def test_default_model_path_is_the_active_production_pipeline():
    assert evaluate_model.DEFAULT_MODEL_PATH.name == (
        "spam_pipeline_logistic_regression_balanced.joblib"
    )


def test_existing_evaluation_artifacts_require_explicit_overwrite_opt_in(
    tmp_path: Path,
):
    metrics_path = tmp_path / "metrics.json"
    confusion_matrix_path = tmp_path / "confusion_matrix.png"
    metrics_path.write_text("approved metrics", encoding="utf-8")
    confusion_matrix_path.write_bytes(b"approved image")

    with pytest.raises(FileExistsError, match="--allow-overwrite"):
        evaluate_model.evaluate_saved_model(
            model_path=tmp_path / "model.joblib",
            test_data_path=tmp_path / "test_data.csv",
            metrics_path=metrics_path,
            confusion_matrix_path=confusion_matrix_path,
        )

    assert metrics_path.read_text(encoding="utf-8") == "approved metrics"
    assert confusion_matrix_path.read_bytes() == b"approved image"


def test_metrics_writer_requires_opt_in_for_existing_file(tmp_path: Path):
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text("old", encoding="utf-8")

    with pytest.raises(FileExistsError, match="--allow-overwrite"):
        evaluate_model.save_metrics_json({"accuracy": 1.0}, metrics_path)

    evaluate_model.save_metrics_json(
        {"accuracy": 1.0},
        metrics_path,
        allow_overwrite=True,
    )
    assert '"accuracy": 1.0' in metrics_path.read_text(encoding="utf-8")


def test_cli_accepts_explicit_model_path_and_overwrite_flag(
    monkeypatch,
    tmp_path: Path,
):
    explicit_model_path = tmp_path / "backup-model.joblib"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_model.py",
            "--model-path",
            str(explicit_model_path),
            "--allow-overwrite",
        ],
    )

    arguments = evaluate_model.parse_arguments()

    assert arguments.model_path == explicit_model_path
    assert arguments.allow_overwrite is True
