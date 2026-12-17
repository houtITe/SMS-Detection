"""Integration tests for the SMS Spam Detection REST API."""

import json
from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from app import (
    APPLICATION_NAME,
    METRICS_PATH,
    MODEL_EXTENSION_KEY,
    MODEL_PATH,
    ORIGINAL_MODEL_BACKUP_PATH,
    app as flask_app,
    create_app,
)


@pytest.fixture
def api_client():
    """Provide a Flask test client using the real trained model."""
    flask_app.config.update(TESTING=True)
    return flask_app.test_client()


def test_production_model_is_the_evaluated_balanced_logistic_pipeline():
    pipeline = flask_app.extensions[MODEL_EXTENSION_KEY]

    assert MODEL_PATH.name == "spam_pipeline_logistic_regression_balanced.joblib"
    assert isinstance(pipeline.named_steps["tfidf"], TfidfVectorizer)
    assert pipeline.named_steps["tfidf"].lowercase is True
    assert pipeline.named_steps["tfidf"].stop_words == "english"
    assert pipeline.named_steps["tfidf"].ngram_range == (1, 2)
    assert pipeline.named_steps["tfidf"].min_df == 1
    assert isinstance(pipeline.named_steps["classifier"], LogisticRegression)
    assert pipeline.named_steps["classifier"].class_weight == "balanced"
    assert pipeline.classes_.tolist() == ["ham", "spam"]


def test_original_multinomial_nb_pipeline_remains_available_as_backup():
    backup_pipeline = joblib.load(ORIGINAL_MODEL_BACKUP_PATH)

    assert isinstance(backup_pipeline.named_steps["classifier"], MultinomialNB)


def test_health_endpoint_reports_model_status(api_client):
    response = api_client.get("/api/health")

    assert response.status_code == 200
    assert response.get_json() == {
        "application_name": APPLICATION_NAME,
        "api_status": "running",
        "model_status": "loaded",
    }


def test_favicon_is_served(api_client):
    response = api_client.get("/favicon.ico")

    assert response.status_code == 200
    assert response.mimetype == "image/svg+xml"
    assert b"SPAMGUARD AI" in response.data


def test_spam_message_returns_category_and_probabilities(api_client):
    response = api_client.post(
        "/api/predict",
        json={"message": "Congratulations! You have won a free prize. Call now to claim."},
    )

    response_data = response.get_json()
    assert response.status_code == 200
    assert response_data["prediction"] == "spam"
    assert set(response_data["probabilities"]) == {"ham", "spam"}
    assert response_data["probabilities"]["spam"] > 0.5
    assert sum(response_data["probabilities"].values()) == pytest.approx(1.0)


def test_ham_message_returns_category_and_probabilities(api_client):
    response = api_client.post(
        "/api/predict",
        json={"message": "Hey, are we still meeting for lunch today?"},
    )

    response_data = response.get_json()
    assert response.status_code == 200
    assert response_data["prediction"] == "ham"
    assert set(response_data["probabilities"]) == {"ham", "spam"}
    assert response_data["probabilities"]["ham"] > 0.5
    assert sum(response_data["probabilities"].values()) == pytest.approx(1.0)


def test_bulk_endpoint_predicts_multiple_valid_messages(api_client):
    response = api_client.post(
        "/api/predict/bulk",
        json={
            "messages": [
                "Congratulations! You have won a free prize. Call now to claim.",
                "Hey, are we still meeting for lunch today?",
            ]
        },
    )

    response_data = response.get_json()
    assert response.status_code == 200
    assert response_data["total_messages"] == 2
    assert response_data["successful_predictions"] == 2
    assert response_data["failed_predictions"] == 0
    assert response_data["processing_time_ms"] >= 0
    assert [result["message_number"] for result in response_data["predictions"]] == [
        1,
        2,
    ]
    assert [result["prediction"] for result in response_data["predictions"]] == [
        "spam",
        "ham",
    ]
    for prediction_result in response_data["predictions"]:
        assert prediction_result["status"] == "success"
        assert set(prediction_result["probabilities"]) == {"ham", "spam"}
        assert sum(prediction_result["probabilities"].values()) == pytest.approx(1.0)


def test_bulk_endpoint_reports_invalid_messages_without_stopping_batch(api_client):
    response = api_client.post(
        "/api/predict/bulk",
        json={
            "messages": [
                "Congratulations! Claim your prize now.",
                "   ",
                42,
                "Hey, are we still meeting for lunch today?",
            ]
        },
    )

    response_data = response.get_json()
    assert response.status_code == 200
    assert response_data["total_messages"] == 4
    assert response_data["successful_predictions"] == 2
    assert response_data["failed_predictions"] == 2
    assert [result["status"] for result in response_data["predictions"]] == [
        "success",
        "failed",
        "failed",
        "success",
    ]
    assert response_data["predictions"][1]["error"]["code"] == "invalid_input"
    assert response_data["predictions"][2]["message"] is None


def test_bulk_endpoint_rejects_empty_batch(api_client):
    response = api_client.post("/api/predict/bulk", json={"messages": []})

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_input"


def test_bulk_endpoint_rejects_more_than_100_messages(api_client):
    response = api_client.post(
        "/api/predict/bulk",
        json={"messages": ["Message"] * 101},
    )

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_input"


def test_bulk_endpoint_accepts_exactly_100_messages(api_client):
    response = api_client.post(
        "/api/predict/bulk",
        json={"messages": ["Hey, are we still meeting for lunch today?"] * 100},
    )

    response_data = response.get_json()
    assert response.status_code == 200
    assert response_data["total_messages"] == 100
    assert response_data["successful_predictions"] == 100
    assert response_data["failed_predictions"] == 0


def test_bulk_endpoint_requires_messages_array(api_client):
    missing_field_response = api_client.post("/api/predict/bulk", json={})
    invalid_type_response = api_client.post(
        "/api/predict/bulk",
        json={"messages": "This is not an array."},
    )

    assert missing_field_response.status_code == 400
    assert missing_field_response.get_json()["error"]["code"] == "invalid_input"
    assert invalid_type_response.status_code == 400
    assert invalid_type_response.get_json()["error"]["code"] == "invalid_input"


def test_bulk_endpoint_rejects_invalid_json_and_content_type(api_client):
    invalid_json_response = api_client.post(
        "/api/predict/bulk",
        data='{"messages":',
        content_type="application/json",
    )
    invalid_content_type_response = api_client.post(
        "/api/predict/bulk",
        data='{"messages":["Hello"]}',
        content_type="text/plain",
    )

    assert invalid_json_response.status_code == 400
    assert invalid_json_response.get_json()["error"]["code"] == "invalid_json"
    assert invalid_content_type_response.status_code == 400
    assert (
        invalid_content_type_response.get_json()["error"]["code"]
        == "invalid_content_type"
    )


def test_bulk_probabilities_match_single_message_endpoint(api_client):
    sms_message_text = "Congratulations! You have won a free prize. Call now to claim."
    single_response = api_client.post(
        "/api/predict",
        json={"message": sms_message_text},
    )
    bulk_response = api_client.post(
        "/api/predict/bulk",
        json={"messages": [sms_message_text]},
    )

    assert single_response.status_code == 200
    assert bulk_response.status_code == 200
    single_prediction = single_response.get_json()
    bulk_prediction = bulk_response.get_json()["predictions"][0]
    assert bulk_prediction["prediction"] == single_prediction["prediction"]
    assert bulk_prediction["probabilities"] == pytest.approx(
        single_prediction["probabilities"]
    )


def test_empty_message_returns_bad_request(api_client):
    response = api_client.post("/api/predict", json={"message": "  "})

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_input"


def test_missing_message_returns_bad_request(api_client):
    response = api_client.post("/api/predict", json={})

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_input"


def test_invalid_json_returns_bad_request(api_client):
    response = api_client.post(
        "/api/predict",
        data='{"message":',
        content_type="application/json",
    )

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_json"


def test_non_string_message_returns_bad_request(api_client):
    response = api_client.post("/api/predict", json={"message": 42})

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_input"


def test_metrics_endpoint_returns_saved_metrics(api_client):
    response = api_client.get("/api/metrics")

    with METRICS_PATH.open("r", encoding="utf-8") as metrics_file:
        saved_evaluation_metrics = json.load(metrics_file)

    assert response.status_code == 200
    assert response.get_json() == {"evaluation_metrics": saved_evaluation_metrics}


def test_missing_metrics_file_returns_sanitized_internal_error(tmp_path: Path):
    api_app = create_app(metrics_path=tmp_path / "missing_metrics.json")
    api_client_with_missing_metrics = api_app.test_client()

    response = api_client_with_missing_metrics.get("/api/metrics")

    assert response.status_code == 500
    assert response.get_json()["error"]["code"] == "internal_server_error"
    assert "missing_metrics.json" not in response.get_data(as_text=True)


def test_malformed_metrics_file_returns_sanitized_internal_error(tmp_path: Path):
    malformed_metrics_path = tmp_path / "malformed_metrics.json"
    malformed_metrics_path.write_text("{not valid json", encoding="utf-8")
    api_app = create_app(metrics_path=malformed_metrics_path)
    api_client_with_malformed_metrics = api_app.test_client()

    response = api_client_with_malformed_metrics.get("/api/metrics")

    assert response.status_code == 500
    assert response.get_json()["error"]["code"] == "internal_server_error"
    assert "malformed_metrics.json" not in response.get_data(as_text=True)


def test_missing_model_file_returns_service_unavailable(tmp_path: Path):
    api_app = create_app(model_path=tmp_path / "missing_model.joblib")
    api_app.config.update(TESTING=True)
    api_client_with_missing_model = api_app.test_client()

    health_response = api_client_with_missing_model.get("/api/health")
    prediction_response = api_client_with_missing_model.post(
        "/api/predict",
        json={"message": "A message that cannot be classified without the model."},
    )

    assert health_response.status_code == 200
    assert health_response.get_json()["model_status"] == "unavailable"
    assert prediction_response.status_code == 503
    assert "missing_model.joblib" not in prediction_response.get_data(as_text=True)


def test_bulk_prediction_returns_service_unavailable_without_model(tmp_path: Path):
    api_app = create_app(model_path=tmp_path / "missing_model.joblib")
    api_client_without_model = api_app.test_client()

    response = api_client_without_model.post(
        "/api/predict/bulk",
        json={"messages": ["A message that needs the trained model."]},
    )

    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "model_unavailable"


def test_corrupt_model_file_is_reported_as_unavailable(tmp_path: Path):
    corrupt_model_path = tmp_path / "corrupt_model.joblib"
    corrupt_model_path.write_bytes(b"not a serialized model")

    api_app = create_app(model_path=corrupt_model_path)

    assert api_app.extensions[MODEL_EXTENSION_KEY] is None


def test_unknown_route_returns_json_not_found(api_client):
    response = api_client.get("/api/does-not-exist")

    assert response.status_code == 404
    assert response.get_json()["error"]["code"] == "not_found"


def test_unsupported_method_returns_json_method_not_allowed(api_client):
    response = api_client.post("/api/health", json={})

    assert response.status_code == 405
    assert response.get_json()["error"]["code"] == "method_not_allowed"


def test_prediction_failure_returns_sanitized_internal_error(
    api_client,
    monkeypatch,
):
    class FailingPredictionPipeline:
        def predict(self, messages):
            assert messages
            raise RuntimeError("private prediction details")

    monkeypatch.setitem(
        flask_app.extensions,
        MODEL_EXTENSION_KEY,
        FailingPredictionPipeline(),
    )

    response = api_client.post(
        "/api/predict",
        json={"message": "This request triggers the controlled failure."},
    )

    assert response.status_code == 500
    assert "private prediction details" not in response.get_data(as_text=True)
    assert response.get_json()["error"]["code"] == "internal_server_error"
