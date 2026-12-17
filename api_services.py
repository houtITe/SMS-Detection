"""Model, input-validation, and evaluation-metrics services for the API."""

import json
from pathlib import Path
from typing import Any, TypedDict

import joblib
from sklearn.pipeline import Pipeline


class ModelLoadError(RuntimeError):
    """Raised when the saved spam-detection pipeline cannot be loaded."""


class ModelUnavailableError(RuntimeError):
    """Raised when a prediction is requested without a loaded model."""


class InvalidSmsMessageInput(ValueError):
    """Raised when an API request does not contain a valid SMS message."""


class SmsPredictionResult(TypedDict):
    """Prediction response values produced by the trained pipeline."""

    prediction: str
    probabilities: dict[str, float]


MAX_BULK_SMS_MESSAGES = 100


def load_trained_spam_detection_pipeline(model_path: Path) -> Pipeline:
    """Load and verify the existing fitted Scikit-learn pipeline."""
    try:
        trained_spam_detection_pipeline = joblib.load(model_path)
    except Exception as error:
        raise ModelLoadError(
            "The trained spam-detection model could not be loaded."
        ) from error

    if not isinstance(trained_spam_detection_pipeline, Pipeline):
        raise ModelLoadError("The saved model is not a Scikit-learn Pipeline.")
    if not callable(getattr(trained_spam_detection_pipeline, "predict", None)):
        raise ModelLoadError("The saved pipeline does not support predictions.")
    if not callable(getattr(trained_spam_detection_pipeline, "predict_proba", None)):
        raise ModelLoadError("The saved pipeline does not support probabilities.")

    return trained_spam_detection_pipeline


def validate_sms_message_input(input_message_data: object) -> str:
    """Validate a JSON payload and return its trimmed SMS message text."""
    if not isinstance(input_message_data, dict):
        raise InvalidSmsMessageInput("The JSON request body must be an object.")
    if "message" not in input_message_data:
        raise InvalidSmsMessageInput("The request must include a 'message' field.")

    sms_message_text = input_message_data["message"]
    if not isinstance(sms_message_text, str):
        raise InvalidSmsMessageInput("The 'message' field must be a string.")

    sms_message_text = sms_message_text.strip()
    if not sms_message_text:
        raise InvalidSmsMessageInput("The 'message' field cannot be empty.")

    return sms_message_text


def validate_sms_messages_input(input_message_data: object) -> list[object]:
    """Validate a bulk-prediction request and return its message values."""
    if not isinstance(input_message_data, dict):
        raise InvalidSmsMessageInput("The JSON request body must be an object.")
    if "messages" not in input_message_data:
        raise InvalidSmsMessageInput("The request must include a 'messages' field.")

    sms_message_values = input_message_data["messages"]
    if not isinstance(sms_message_values, list):
        raise InvalidSmsMessageInput("The 'messages' field must be an array.")
    if not sms_message_values:
        raise InvalidSmsMessageInput("The 'messages' array cannot be empty.")
    if len(sms_message_values) > MAX_BULK_SMS_MESSAGES:
        raise InvalidSmsMessageInput(
            f"The 'messages' array cannot contain more than "
            f"{MAX_BULK_SMS_MESSAGES} messages."
        )

    return sms_message_values


def _create_sms_prediction_result(
    predicted_category: object,
    prediction_probabilities: Any,
    trained_spam_detection_pipeline: Pipeline,
) -> SmsPredictionResult:
    """Format classifier output using the fitted pipeline's class ordering."""
    category_probabilities = {
        str(category): float(probability)
        for category, probability in zip(
            trained_spam_detection_pipeline.classes_,
            prediction_probabilities,
            strict=True,
        )
    }

    return {
        "prediction": str(predicted_category),
        "probabilities": category_probabilities,
    }


def predict_sms_message_category(
    trained_spam_detection_pipeline: Pipeline,
    sms_message_text: str,
) -> SmsPredictionResult:
    """Predict an SMS category and return its actual class probabilities."""
    predicted_category = trained_spam_detection_pipeline.predict(
        [sms_message_text]
    )[0]
    prediction_probabilities = trained_spam_detection_pipeline.predict_proba(
        [sms_message_text]
    )[0]
    return _create_sms_prediction_result(
        predicted_category,
        prediction_probabilities,
        trained_spam_detection_pipeline,
    )


def predict_sms_message_categories(
    trained_spam_detection_pipeline: Pipeline,
    sms_message_texts: list[str],
) -> list[SmsPredictionResult]:
    """Predict multiple SMS messages in one call to the loaded pipeline."""
    if not sms_message_texts:
        return []

    predicted_categories = trained_spam_detection_pipeline.predict(
        sms_message_texts
    )
    prediction_probabilities = trained_spam_detection_pipeline.predict_proba(
        sms_message_texts
    )

    return [
        _create_sms_prediction_result(
            predicted_category,
            message_probabilities,
            trained_spam_detection_pipeline,
        )
        for predicted_category, message_probabilities in zip(
            predicted_categories,
            prediction_probabilities,
            strict=True,
        )
    ]


def retrieve_model_evaluation_metrics(metrics_path: Path) -> dict[str, Any]:
    """Read the actual evaluation metrics previously saved by evaluate_model.py."""
    with metrics_path.open("r", encoding="utf-8") as metrics_file:
        evaluation_metrics = json.load(metrics_file)

    if not isinstance(evaluation_metrics, dict):
        raise ValueError("The saved evaluation metrics must be a JSON object.")

    return evaluation_metrics