SMS Spam Detection Using Machine Learning

🌐 Live Demo: https://sms-detection.onrender.com/
# SPAMGUARD AI: SMS Spam Detection
SPAMGUARD AI is an educational machine-learning and Flask web application that classifies short SMS text as `spam` or `ham`. The application loads a saved, project-trained TF-IDF plus balanced Logistic Regression pipeline and exposes both a dashboard and JSON API.

This is an academic prototype, not a production filtering service. The model was trained using the supplied labeled dataset; it is not a third-party or pre-trained model.

## Objectives

- Clean and inspect a labeled SMS corpus.
- Build a leakage-safe text-classification pipeline.
- Compare a Multinomial Naive Bayes baseline with Logistic Regression candidates.
- Evaluate the selected candidate on a fixed, reserved test split.
- Provide individual and bulk predictions through Flask.
- Demonstrate model status, predictions, probabilities, metrics, and a confusion matrix in a browser dashboard.

## Technologies

- Python 3.13
- Pandas and NumPy for data handling
- Scikit-learn for TF-IDF, pipelines, classifiers, metrics, and validation
- Joblib for model persistence
- Flask for the REST API and server-rendered dashboard route
- HTML5, CSS3, Vanilla JavaScript, and inline SVG icons for the interface
- Matplotlib for evaluation visualizations
- pytest for backend integration and safety tests

## Project structure

```text
sms-spam-detection/
|-- data/
|   |-- sms+spam+collection/       # Original corpus and local readme
|   |-- cleaned_sms.csv             # Cleaned labeled dataset used by training workflows
|   `-- additional/                 # Separate, review-oriented dataset area and Khmer template
|-- models/
|   |-- spam_pipeline_logistic_regression_balanced.joblib  # Active production model
|   `-- spam_pipeline.joblib                               # MultinomialNB backup
|-- reports/
|   |-- test_data.csv               # Fixed reserved test split (consumed)
|   |-- metrics.json                # Approved final-test metrics
|   |-- additional_dataset_audit.md # Quality audit of synthetic pilot dataset
|   `-- *.png                        # Evaluation and distribution charts
|-- experiments/
|   |-- train_experiments.py        # Isolated classifier CV comparison
|   |-- train_char_experiments.py   # Isolated char_wb and combined TF-IDF CV workflow
|   |-- evaluate_final_candidates.py
|   |-- README.md                   # Experiment usage and manual promotion guide
|   |-- models/                     # Timestamped experiment artifacts (not production)
|   `-- results/                    # Cross-validation and final comparison results
|-- templates/index.html            # Dashboard HTML
|-- static/css/style.css            # Dashboard styles
|-- static/js/app.js                # Dashboard/API integration
|-- explore_data.py                 # Dataset inspection and cleaning
|-- text_cleaning.py                # Shared SMS text cleaner (preserves Khmer Unicode)
|-- train_model.py                  # Guarded TF-IDF + MultinomialNB baseline trainer
|-- evaluate_model.py               # Safe evaluation utility for saved pipelines
|-- validate_additional_dataset.py  # Validator for data/additional/ CSVs
|-- api_services.py                 # Loading, validation, prediction, metrics services
|-- app.py                          # Flask application factory and routes
|-- tests/                          # Backend, cleaning, training, and evaluation tests
|-- requirements.txt                # Runtime dependencies
|-- requirements-dev.txt            # Runtime plus pytest
|-- README.md
`-- report.md                       # Academic report
```

## Dataset and preprocessing

The project uses the SMS Spam Collection v.1, a pre-existing English SMS corpus with `ham` and `spam` labels. The original corpus contains 5,574 messages according to the local corpus readme. The cleaning workflow in `explore_data.py` reads tab-separated records, removes missing rows and duplicate rows, retains only the two valid labels, resets the index, and writes `data/cleaned_sms.csv`.

The verified cleaned snapshot used by the dashboard contains 5,169 messages: 4,516 ham and 653 spam. The model input columns are `message` and `label`. The dataset is labeled before training; the application does not label new messages manually.

The original corpus provenance and recommended citation are documented in `data/sms+spam+collection/readme`. Additional records in `data/additional/` are kept separate and are not incorporated into the approved model or test split. `data/additional/khmer_sms_template.csv` provides a header-only template (0 records) validated by `validate_additional_dataset.py` for future collection of real, anonymized Khmer messages; **Khmer SMS classification is not currently supported or evaluated.**

## Model methodology

### TF-IDF

`TfidfVectorizer` converts each SMS into numeric features based on word importance. The fitted configuration uses lowercase text, English stop words, word unigrams and bigrams (`ngram_range=(1, 2)`), and `min_df=1`. The vectorizer is inside the Scikit-learn pipeline so it is fitted only on training data and then reused unchanged for predictions.

### Training and model selection

The `train_model.py` workflow creates a stratified 80/20 split with `random_state=42`, fits the TF-IDF plus `MultinomialNB` baseline on the training partition (`models/spam_pipeline.joblib`), and evaluates that same `MultinomialNB` pipeline into `reports/baseline_nb/`. Before writing any files, `train_model.py` checks existing output paths (`models/spam_pipeline.joblib`, `reports/baseline_nb/metrics.json`, and `reports/baseline_nb/confusion_matrix.png`) and refuses to overwrite them unless `--allow-overwrite` is explicitly passed. If `reports/test_data.csv` already exists, `train_model.py` verifies that the reconstructed split matches it instead of rewriting it.

### Production vs. experimental models

The project strictly separates the active production model from isolated experimental candidates:

- **Active production model (loaded by `app.py`):** `models/spam_pipeline_logistic_regression_balanced.joblib` (`TfidfVectorizer` word 1–2 grams with English stop words + `LogisticRegression(class_weight="balanced")`). Class weighting gives the minority spam class more influence during fitting without changing the prediction threshold.
- **Backup baseline model:** `models/spam_pipeline.joblib` (`MultinomialNB`).
- **Experimental candidates (`experiments/models/`):** Saved in timestamped run folders for isolated review only. Flask never loads from `experiments/models/`, and experimental candidates are never promoted automatically.

### Isolated cross-validation workflows

- `experiments/train_experiments.py` compares `MultinomialNB`, unweighted `LogisticRegression`, and balanced `LogisticRegression` using five stratified folds on the 4,135-row training partition.
- `experiments/train_char_experiments.py` uses the same 4,135-row training partition and the same five stratified folds (fold hash `79dbdb08ece4350265de2b0d4af514f0a4d40aba07a65c194013110a1c0cb924`) to compare balanced `LogisticRegression` across:
  1. the current word TF-IDF baseline (`C = 1`),
  2. `char_wb` 2–5 grams with `text_cleaning.clean_sms_text` (`C = 1, 5, 10`), and
  3. combined word + `char_wb` features (`FeatureUnion`) with `text_cleaning.clean_sms_text` (`C = 1, 5, 10`).

`text_cleaning.clean_sms_text` lowercases text and replaces URLs and ASCII numbers with `__url__` and `__num__` tokens while keeping Khmer Unicode characters intact. All CV results below are pooled out-of-fold metrics on the 4,135 training rows; `reports/test_data.csv` is verified for split integrity only and is never scored or used for selection.

#### Training-only 5-fold cross-validation results (`experiments/results/char_20261217T093952097718Z/`)

| Candidate | Feature Family | C | Spam precision | Spam recall | Spam F1-score | PR-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `word_tfidf_baseline_c1` | `word_baseline` | 1 | 0.8966 | 0.9138 | 0.9051 | 0.9499 |
| `char_wb_2_5_c1` | `char_wb` | 1 | 0.8549 | 0.9368 | 0.8940 | 0.9564 |
| `char_wb_2_5_c5` | `char_wb` | 5 | 0.9106 | 0.9368 | 0.9235 | 0.9746 |
| `char_wb_2_5_c10` | `char_wb` | 10 | 0.9228 | 0.9387 | 0.9307 | 0.9781 |
| `word_char_wb_combined_c1` | `word_plus_char_wb` | 1 | 0.8690 | 0.9406 | 0.9034 | 0.9485 |
| `word_char_wb_combined_c5` | `word_plus_char_wb` | 5 | 0.9126 | 0.9406 | 0.9264 | 0.9696 |
| **`word_char_wb_combined_c10`** | `word_plus_char_wb` | 10 | **0.9264** | **0.9406** | **0.9335** | **0.9745** |

`word_char_wb_combined_c10` is **Cross-validated only: not promoted and not tested on unseen data.** These cross-validation scores must not be directly compared with the final held-out test metrics below.

## Final held-out evaluation

The approved comparison uses the fixed reserved test split of 1,034 messages: 903 ham and 131 spam. Neither candidate was fitted on this test split, and no prediction threshold was tuned against it.

| Metric | MultinomialNB backup | Balanced Logistic Regression active |
|---|---:|---:|
| Accuracy | 95.36% | **97.49%** |
| Spam precision | 100.00% | **91.34%** |
| Spam recall | 63.36% | **88.55%** |
| Spam F1-score | 77.57% | **89.92%** |
| Average Precision / PR-AUC | 94.51% | **95.01%** |

The active model improves spam recall and F1 while accepting lower precision. This means it catches more spam in this test comparison, but it also flags some legitimate messages as spam.

### Confusion matrix

For the active model, rows are actual labels and columns are predicted labels in the order `ham, spam`:

```text
[[892, 11],
 [ 15, 116]]
```

- 892 ham messages were correctly classified as ham.
- 11 ham messages were incorrectly classified as spam (false positives).
- 15 spam messages were incorrectly classified as ham (false negatives).
- 116 spam messages were correctly classified as spam.

These are results on one fixed labeled test split, not a guarantee of future real-world accuracy. Average Precision describes ranking quality and is not a guarantee that returned probabilities are calibrated.

## Flask application

`app.py` creates the Flask application, loads the active pipeline once at startup, registers routes, serves the dashboard, and converts API errors to JSON. `api_services.py` provides model validation, input validation, individual prediction, bulk prediction, and saved-metrics loading.

If the model cannot be loaded, the application still starts. `/api/health` reports `model_status: "unavailable"`, and prediction requests return HTTP 503.

### `GET /api/health`

Reports application and model readiness:

```json
{
  "application_name": "SMS Spam Detection API",
  "api_status": "running",
  "model_status": "loaded"
}
```

### `POST /api/predict`

Request:

```json
{
  "message": "Congratulations! You have won a free prize. Call now to claim."
}
```

The message must be a non-empty string. The response contains `prediction` and the fitted pipeline's `ham` and `spam` probabilities. Invalid JSON, missing fields, empty strings, non-string values, and non-JSON content types return HTTP 400.

### `POST /api/predict/bulk`

Request:

```json
{
  "messages": [
    "Congratulations! You won a prize.",
    "Hey, are you still coming over?"
  ]
}
```

The array must contain 1 to 100 entries. Valid entries are classified in one call using the same active pipeline as individual prediction. Results preserve input order and include a 1-based `message_number`, status, predicted category and probabilities, and error details where applicable. Invalid entries do not prevent valid entries in the same batch from being classified.

### `GET /api/metrics`

Returns the saved contents of `reports/metrics.json` under `evaluation_metrics`. The API serves these approved metrics; it does not recalculate them during a request.

API errors use an object such as:

```json
{
  "error": {
    "code": "invalid_input",
    "message": "..."
  }
}
```

## Installation and use

From the project root in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python app.py
```

The development server listens at `http://127.0.0.1:5000`. `HOST` and `PORT` environment variables can override the defaults. The saved model must already exist; starting the application does not train a model or refit TF-IDF.

Run the automated test suite with:

```powershell
.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider
```

The suite contains 43 tests covering model selection, backup availability, health, individual and bulk predictions, probability consistency, validation, metrics handling, unavailable models, sanitized errors, evaluation-artifact overwrite protection, `clean_sms_text` (including Khmer preservation and `joblib` reload), and `train_model.py` overwrite and split-verification safeguards.

## Limitations

- This is an academic prototype, not production-grade security or an operational spam-filtering service.
- The final scores come from one fixed held-out split and may not represent future SMS traffic.
- The corpus is historical and English-language; performance may change for other languages, domains, or message campaigns.
- **Khmer SMS classification is not currently supported or evaluated.** `text_cleaning.py` and `data/additional/khmer_sms_template.csv` are preparation only, and no labeled Khmer evaluation data exists yet.
- `word_char_wb_combined_c10` is **Cross-validated only: not promoted and not tested on unseen data.** `reports/test_data.csv` is already consumed and cannot be used to test new candidates.
- The precision/recall trade-off means both false positives and false negatives remain possible.
- The returned class probabilities are model outputs and are not presented as guaranteed calibrated probabilities.
- There is no database, authentication, user management, or persistent prediction history.
- The Flask development server is intended for demonstration, not production deployment.
- Browser-level visual and responsive testing requires a browser automation environment; backend tests do not replace that testing.
