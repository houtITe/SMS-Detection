"""Flask REST API for the existing SMS spam-detection model."""

import os
from time import perf_counter
from pathlib import Path
from typing import Any

from flask import Flask, Response, current_app, jsonify, render_template, request
from werkzeug.exceptions import BadRequest, HTTPException

from api_services import (
    InvalidSmsMessageInput,
    ModelLoadError,
    ModelUnavailableError,
    load_trained_spam_detection_pipeline,
    predict_sms_message_categories,
    predict_sms_message_category,
    retrieve_model_evaluation_metrics,
    validate_sms_message_input,
    validate_sms_messages_input,
)


APPLICATION_NAME = "SMS Spam Detection API"
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "spam_pipeline_logistic_regression_balanced.joblib"
ORIGINAL_MODEL_BACKUP_PATH = BASE_DIR / "models" / "spam_pipeline.joblib"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"
MODEL_EXTENSION_KEY = "trained_spam_detection_pipeline"
METRICS_PATH_EXTENSION_KEY = "model_evaluation_metrics_path"


def create_json_error_response(
    status_code: int,
    error_code: str,
    error_message: str,
) -> tuple[Response, int]:
    """Create the consistent JSON response used for API errors."""
    return (
        jsonify(
            {
                "error": {
                    "code": error_code,
                    "message": error_message,
                }
            }
        ),
        status_code,
    )


def create_app(
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> Flask:
    """Create the Flask app and load the trained pipeline once at startup."""
    api_app = Flask(__name__)

    try:
        trained_spam_detection_pipeline = load_trained_spam_detection_pipeline(
            model_path
        )
    except ModelLoadError:
        api_app.logger.exception(
            "The trained model is unavailable; prediction requests will be disabled."
        )
        trained_spam_detection_pipeline = None

    api_app.extensions[MODEL_EXTENSION_KEY] = trained_spam_detection_pipeline
    api_app.extensions[METRICS_PATH_EXTENSION_KEY] = metrics_path

    @api_app.get("/")
    def index() -> str:
        """Preserve the project's existing dashboard route."""
        return render_template("index.html")

    @api_app.get("/favicon.ico")
    def favicon() -> Response:
        """Serve the dashboard favicon at the conventional browser path."""
        return api_app.send_static_file("favicon.svg")

    @api_app.get("/api/health")
    def health_check() -> tuple[Response, int]:
        """Report API availability and model loading status."""
        model_is_loaded = (
            api_app.extensions[MODEL_EXTENSION_KEY] is not None
        )
        return (
            jsonify(
                {
                    "application_name": APPLICATION_NAME,
                    "api_status": "running",
                    "model_status": "loaded" if model_is_loaded else "unavailable",
                }
            ),
            200,
        )

    @api_app.post("/api/predict")
    def predict_sms_message() -> tuple[Response, int]:
        """Validate a message and return its category and class probabilities."""
        if not request.is_json:
            return create_json_error_response(
                400,
                "invalid_content_type",
                "Content-Type must be application/json.",
            )

        try:
            input_message_data: Any = request.get_json()
        except BadRequest:
            return create_json_error_response(
                400,
                "invalid_json",
                "The request body must contain valid JSON.",
            )

        try:
            sms_message_text = validate_sms_message_input(input_message_data)
        except InvalidSmsMessageInput as error:
            return create_json_error_response(400, "invalid_input", str(error))

        trained_spam_detection_pipeline = api_app.extensions[MODEL_EXTENSION_KEY]
        if trained_spam_detection_pipeline is None:
            raise ModelUnavailableError("The trained model is unavailable.")

        prediction_result = predict_sms_message_category(
            trained_spam_detection_pipeline,
            sms_message_text,
        )
        return jsonify(prediction_result), 200

    @api_app.post("/api/predict/bulk")
    def predict_sms_messages_bulk() -> tuple[Response, int]:
        """Validate and classify a bounded batch with the loaded pipeline."""
        if not request.is_json:
            return create_json_error_response(
                400,
                "invalid_content_type",
                "Content-Type must be application/json.",
            )

        try:
            input_message_data: Any = request.get_json()
        except BadRequest:
            return create_json_error_response(
                400,
                "invalid_json",
                "The request body must contain valid JSON.",
            )

        try:
            input_sms_messages = validate_sms_messages_input(input_message_data)
        except InvalidSmsMessageInput as error:
            return create_json_error_response(400, "invalid_input", str(error))

        processing_started = perf_counter()
        bulk_prediction_results: list[dict[str, Any] | None] = [
            None
        ] * len(input_sms_messages)
        valid_message_positions: list[int] = []
        valid_sms_message_texts: list[str] = []

        for message_position, input_sms_message in enumerate(input_sms_messages):
            try:
                sms_message_text = validate_sms_message_input(
                    {"message": input_sms_message}
                )
            except InvalidSmsMessageInput as error:
                bulk_prediction_results[message_position] = {
                    "message_number": message_position + 1,
                    "message": (
                        input_sms_message
                        if isinstance(input_sms_message, str)
                        else None
                    ),
                    "status": "failed",
                    "prediction": None,
                    "probabilities": None,
                    "error": {
                        "code": "invalid_input",
                        "message": str(error),
                    },
                }
            else:
                valid_message_positions.append(message_position)
                valid_sms_message_texts.append(sms_message_text)

        if valid_sms_message_texts:
            trained_spam_detection_pipeline = api_app.extensions[
                MODEL_EXTENSION_KEY
            ]
            if trained_spam_detection_pipeline is None:
                raise ModelUnavailableError("The trained model is unavailable.")

            valid_prediction_results = predict_sms_message_categories(
                trained_spam_detection_pipeline,
                valid_sms_message_texts,
            )
            for message_position, sms_message_text, prediction_result in zip(
                valid_message_positions,
                valid_sms_message_texts,
                valid_prediction_results,
                strict=True,
            ):
                bulk_prediction_results[message_position] = {
                    "message_number": message_position + 1,
                    "message": sms_message_text,
                    "status": "success",
                    **prediction_result,
                    "error": None,
                }

        completed_prediction_results = [
            prediction_result
            for prediction_result in bulk_prediction_results
            if prediction_result is not None
        ]
        successful_prediction_count = sum(
            result["status"] == "success"
            for result in completed_prediction_results
        )
        failed_prediction_count = (
            len(input_sms_messages) - successful_prediction_count
        )

        return (
            jsonify(
                {
                    "total_messages": len(input_sms_messages),
                    "successful_predictions": successful_prediction_count,
                    "failed_predictions": failed_prediction_count,
                    "processing_time_ms": round(
                        (perf_counter() - processing_started) * 1000,
                        3,
                    ),
                    "predictions": completed_prediction_results,
                }
            ),
            200,
        )

    @api_app.get("/api/metrics")
    def get_model_evaluation_metrics() -> tuple[Response, int]:
        """Return the evaluation metrics saved by the evaluation script."""
        evaluation_metrics = retrieve_model_evaluation_metrics(
            api_app.extensions[METRICS_PATH_EXTENSION_KEY]
        )
        return jsonify({"evaluation_metrics": evaluation_metrics}), 200

    @api_app.errorhandler(ModelUnavailableError)
    def handle_model_unavailable(
        error: ModelUnavailableError,
    ) -> tuple[Response, int]:
        """Return 503 when the trained model is unavailable."""
        api_app.logger.warning("Prediction request rejected: %s", error)
        return create_json_error_response(
            503,
            "model_unavailable",
            "The prediction model is currently unavailable.",
        )

    @api_app.errorhandler(HTTPException)
    def handle_http_exception(error: HTTPException) -> tuple[Response, int]:
        """Convert Flask and Werkzeug HTTP errors into consistent JSON."""
        status_code = error.code or 500
        error_details = {
            400: ("invalid_request", "The request could not be processed."),
            404: ("not_found", "The requested endpoint was not found."),
            405: ("method_not_allowed", "The HTTP method is not supported here."),
        }
        error_code, error_message = error_details.get(
            status_code,
            ("http_error", "The request could not be processed."),
        )
        return create_json_error_response(status_code, error_code, error_message)

    @api_app.errorhandler(Exception)
    def handle_unexpected_exception(error: Exception) -> tuple[Response, int]:
        """Log server-side failures while keeping details out of API responses."""
        current_app.logger.exception("Unhandled API error: %s", error)
        return create_json_error_response(
            500,
            "internal_server_error",
            "An internal server error occurred.",
        )

    return api_app


app = create_app()


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
    )
