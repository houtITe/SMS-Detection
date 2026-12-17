# SPAMGUARD AI: SMS Spam Detection Using Machine Learning

## Abstract

SPAMGUARD AI is an academic prototype for classifying short SMS messages as ham or spam. The project uses a pre-existing labeled SMS corpus to train a project-owned text-classification pipeline. Messages are represented with TF-IDF word features, including unigrams and bigrams, and classified with balanced Logistic Regression. The saved model is integrated into a Flask API and a browser dashboard that support individual and bulk prediction.

On the fixed reserved test split of 1,034 messages, the active model achieved 97.49% accuracy, 91.34% spam precision, 88.55% spam recall, 89.92% spam F1-score, and 95.01% Average Precision. Its confusion matrix was `[[892, 11], [15, 116]]`, with ham first and spam second. The results show a recall-oriented improvement over the original Multinomial Naive Bayes baseline, while also introducing false positives. The system is intended for academic demonstration and does not guarantee real-world detection performance.

## 1. Introduction

### 1.1 Background

Unwanted SMS messages can include bulk promotions, scams, deceptive offers, and attempts to obtain sensitive information. Because SMS messages are short and contain recurring language patterns, supervised text classification is a suitable educational machine-learning problem.

SPAMGUARD AI demonstrates the complete path from labeled data inspection to model persistence, API integration, browser interaction, and automated backend testing.

### 1.2 Problem statement

Given the text of an SMS message, classify it into one of two labeled categories:

- `ham`: legitimate or expected communication
- `spam`: unwanted, suspicious, deceptive, or unsolicited communication represented by the corpus labels

The application must return a category and the fitted model's class probabilities while handling invalid requests safely.

### 1.3 Objectives

The project objectives are to:

1. Inspect and clean a labeled SMS dataset.
2. Build a reproducible text-classification pipeline.
3. Compare a Multinomial Naive Bayes baseline with Logistic Regression candidates.
4. Select and preserve an evaluated active model without changing the reserved test split.
5. Integrate the model into Flask individual and bulk prediction endpoints.
6. Provide a dashboard for model status, message scanning, metrics, and confusion-matrix display.
7. Test normal, invalid, degraded, and safety-related application behavior.

### 1.4 Scope

The system is a local educational prototype. It does not provide authentication, a database, persistent user history, production deployment configuration, or production-grade security controls.

## 2. Dataset description and exploratory analysis

### 2.1 Dataset

The project uses the SMS Spam Collection v.1 stored under `data/sms+spam+collection/`. The local corpus readme describes 5,574 English SMS messages labeled `ham` or `spam` and provides the corpus provenance and recommended research citation. The project uses this pre-existing labeled data to train its own models; the active model is not pre-trained or imported from an external prediction service.

The cleaning workflow writes the verified snapshot to `data/cleaned_sms.csv`. The dashboard's documented cleaned snapshot contains 5,169 messages: 4,516 ham and 653 spam. The additional-data area is separate and includes review guidance; it is not used to alter the approved model or reserved test split.

### 2.2 Data preparation

`explore_data.py` reads the tab-separated source file into `label` and `message` columns. It reports dimensions, missing values, duplicates, and label counts. Cleaning removes missing rows, duplicate rows, and labels outside `ham` and `spam`, then resets the index and saves the cleaned CSV and class-distribution chart.

The training workflow validates required columns, missing values, blank messages, and valid labels before fitting. The saved test split contains exactly 1,034 rows: 903 ham and 131 spam.

## 3. Methodology

### 3.1 Train/test separation

The original training workflow creates an 80/20 stratified split with `random_state=42`. The split is made before the pipeline is fitted, and the test rows are persisted in `reports/test_data.csv`. This prevents test messages from contributing to the fitted vocabulary in that workflow.

The final candidate comparison evaluates saved pipelines on this fixed split. Neither candidate was fitted on the final test rows, and no classification threshold was tuned against them.

### 3.2 TF-IDF feature extraction

TF-IDF represents each message numerically using term frequency and inverse document frequency. Common terms receive less distinguishing weight across the corpus, while terms that help differentiate messages receive more weight. The project configuration is:

- lowercase conversion enabled
- English stop words
- word unigrams and bigrams
- `min_df=1`

The vectorizer and classifier are stored together in a Scikit-learn `Pipeline`, so the same fitted transformation is used during API prediction.

### 3.3 Classifiers

The original baseline uses `MultinomialNB`, a common text-classification model. The candidate workflow also reviews unweighted Logistic Regression and balanced Logistic Regression. The active classifier is `LogisticRegression(class_weight="balanced")`. Class weighting gives the less frequent spam class greater influence during fitting; it does not introduce a custom threshold.

### 3.4 Cross-validation versus final testing

The isolated experiment workflow uses five stratified folds on the reconstructed training partition. Its pooled out-of-fold metrics support candidate review and do not use the reserved final test rows for selection.

The approved results below are different: they are final held-out test results from the fixed 1,034-row split. They should not be described as cross-validation results.

## 4. Model development and comparison

The original `train_model.py` script trains and saves the MultinomialNB baseline at `models/spam_pipeline.joblib` (guarded by `--allow-overwrite`, verifying `reports/test_data.csv` rather than rewriting it, and writing baseline reports to `reports/baseline_nb/`). The isolated experiment workflow stores candidate artifacts in timestamped directories. After comparison, the balanced Logistic Regression artifact was integrated as the active model at `models/spam_pipeline_logistic_regression_balanced.joblib`. The original model remains available as a backup.

### 4.1 Final comparison (held-out test split: 1,034 messages)

| Metric | Multinomial Naive Bayes | Balanced Logistic Regression |
|---|---:|---:|
| Accuracy | 95.36% | **97.49%** |
| Spam precision | 100.00% | **91.34%** |
| Spam recall | 63.36% | **88.55%** |
| Spam F1-score | 77.57% | **89.92%** |
| Average Precision | 94.51% | **95.01%** |

The active model improves accuracy, recall, F1-score, and Average Precision in this comparison. The baseline has higher spam precision, meaning it produced fewer false spam flags in the held-out comparison, but it missed more spam messages. The selected model makes the opposite trade-off: improved spam coverage with 11 false positives.

### 4.2 Character and combined TF-IDF cross-validation experiments

A separate isolated experiment script (`experiments/train_char_experiments.py`) was run on the 4,135-row training partition (3,613 ham, 522 spam) using the same five stratified folds (fold hash `79dbdb08ece4350265de2b0d4af514f0a4d40aba07a65c194013110a1c0cb924`) to investigate improving spam recall without sacrificing more than `0.02` in CV precision, and to prepare Unicode-safe preprocessing via `text_cleaning.clean_sms_text` (lowercasing plus `__url__` and `__num__` token normalization while keeping Khmer Unicode characters intact). `reports/test_data.csv` was verified for split integrity only and was not scored.

The following table reports pooled out-of-fold 5-fold cross-validation metrics (`experiments/results/char_20261217T093952097718Z/metrics.json`). Because these scores come from training-partition cross-validation, they must not be combined with or directly compared against the held-out test metrics in Section 4.1:

| Candidate | Feature Family | C | Spam precision | Spam recall | Spam F1-score | PR-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `word_tfidf_baseline_c1` | `word_baseline` | 1 | 0.8966 | 0.9138 | 0.9051 | 0.9499 |
| `char_wb_2_5_c1` | `char_wb` | 1 | 0.8549 | 0.9368 | 0.8940 | 0.9564 |
| `char_wb_2_5_c5` | `char_wb` | 5 | 0.9106 | 0.9368 | 0.9235 | 0.9746 |
| `char_wb_2_5_c10` | `char_wb` | 10 | 0.9228 | 0.9387 | 0.9307 | 0.9781 |
| `word_char_wb_combined_c1` | `word_plus_char_wb` | 1 | 0.8690 | 0.9406 | 0.9034 | 0.9485 |
| `word_char_wb_combined_c5` | `word_plus_char_wb` | 5 | 0.9126 | 0.9406 | 0.9264 | 0.9696 |
| **`word_char_wb_combined_c10`** | `word_plus_char_wb` | 10 | **0.9264** | **0.9406** | **0.9335** | **0.9745** |

Under the experiment selection rule (highest spam recall with CV precision within `0.02` of the `0.8966` baseline CV precision), `word_char_wb_combined_c10` was identified as the recommended experimental candidate. **Cross-validated only: not promoted and not tested on unseen data.** Additionally, while `text_cleaning.py` and the header-only `data/additional/khmer_sms_template.csv` (0 records) prepare for future data collection, **Khmer SMS classification is not currently supported or evaluated.**

## 5. Evaluation and discussion

The approved active-model results are:

- Accuracy: 97.49%
- Spam precision: 91.34%
- Spam recall: 88.55%
- Spam F1-score: 89.92%
- Average Precision: 95.01%
- Test set: 1,034 messages, consisting of 903 ham and 131 spam

Accuracy measures the proportion of all test messages classified correctly. Spam precision measures how many messages predicted as spam were actually spam. Spam recall measures how many actual spam messages were detected. F1-score summarizes spam precision and recall. Average Precision summarizes ranking quality over the model's spam scores; it is not a calibration guarantee.

### 5.1 Confusion matrix

The active-model confusion matrix uses rows for actual labels and columns for predicted labels, ordered as ham and spam:

```text
[[892, 11],
 [ 15, 116]]
```

- True ham predicted ham: 892
- False positives, ham predicted spam: 11
- False negatives, spam predicted ham: 15
- True spam predicted spam: 116

The result reflects a practical precision/recall trade-off. The active model reduces false negatives from the baseline's 48 to 15, but introduces 11 false positives where the baseline produced none. Neither error type is eliminated, and the result does not establish future real-world performance.

## 6. System architecture

The application has four main layers:

1. **Saved artifacts:** the fitted TF-IDF and balanced Logistic Regression pipeline, backup pipeline, fixed test split, and saved metrics.
2. **Prediction services:** `api_services.py` validates messages, loads pipelines, calls `predict()` and `predict_proba()`, and reads saved metrics.
3. **Flask application:** `app.py` loads the active pipeline once at startup, registers routes, serves the dashboard, and formats errors.
4. **Dashboard:** `index.html`, `style.css`, and `app.js` call the API and render status, predictions, probabilities, bulk results, metrics, and the confusion matrix.

The active pipeline is shared by individual and bulk routes through the Flask application extension. The frontend does not retrain models or reproduce classification logic.

## 7. Web application implementation

### 7.1 Health endpoint

`GET /api/health` reports whether Flask is running and whether the active model loaded. A missing or unreadable model leaves the application available but causes prediction requests to return HTTP 503.

### 7.2 Individual prediction

`POST /api/predict` accepts a JSON object containing a non-empty string `message`. It returns the predicted label and ham/spam probabilities. Invalid JSON, missing fields, blank text, non-string values, and incorrect content types return HTTP 400.

### 7.3 Bulk prediction

`POST /api/predict/bulk` accepts 1 to 100 messages. Valid messages are classified together by the active pipeline. Results preserve input order and identify each entry with a 1-based message number. Invalid entries are reported individually without preventing valid entries from being classified.

### 7.4 Metrics endpoint and dashboard

`GET /api/metrics` returns the saved `reports/metrics.json` object. The dashboard uses it to display the approved evaluation metrics and confusion matrix. The dashboard also provides individual and bulk scanning, service/model status, loading states, validation messages, and responsive navigation styles.

## 8. Testing

The automated test suite contains 43 passing tests (verified via `.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider`). Coverage includes:

- active and backup model identity
- health and metrics endpoints
- ham and spam prediction responses
- probability validity and individual/bulk consistency
- bulk ordering, mixed validity, and the 100-message boundary
- empty, malformed, and invalid input
- missing and corrupt models
- missing and malformed metrics files
- HTTP error responses and sanitized internal errors
- evaluation-artifact overwrite protection (`evaluate_model.py`)
- `clean_sms_text` lowercasing, URL/number normalization, Khmer Unicode preservation, and `joblib` pipeline save/reload (`text_cleaning.py`)
- `train_model.py` `--allow-overwrite` safeguard, `reports/test_data.csv` split verification without rewriting, and `reports/baseline_nb/` evaluation targeting

Final system smoke testing also verified dashboard and static-asset loading, model-unavailable behavior, and JavaScript syntax. Browser automation was not available in the test environment, so visual responsive behavior was not independently automated.

## 9. Limitations

- The dataset is historical, labeled, and primarily English-language; it may not represent current or multilingual SMS traffic.
- **Khmer SMS classification is not currently supported or evaluated.** `text_cleaning.py` and `data/additional/khmer_sms_template.csv` (0 records) provide preprocessing and schema preparation only.
- `word_char_wb_combined_c10` is **Cross-validated only: not promoted and not tested on unseen data.** `reports/test_data.csv` is already consumed and cannot be used to test new candidates.
- The final measurements come from one fixed held-out test split and are not guaranteed real-world accuracy estimates.
- The active model trades precision for recall, so both false positives and false negatives remain possible.
- Returned probabilities are model outputs and are not claimed to be calibrated.
- The prototype has no database, authentication, prediction history, or production deployment hardening.
- The Flask development server is intended for demonstration.
- Browser-level responsive testing requires an available browser automation environment.
- The additional dataset area is review-oriented and is not evidence of model performance.

## 10. Conclusion

SPAMGUARD AI demonstrates a complete, reproducible academic workflow for SMS spam classification. A pipeline trained from the supplied labeled corpus transforms messages with TF-IDF and classifies them using balanced Logistic Regression. On the fixed held-out comparison, it achieved 97.49% accuracy and substantially improved spam recall and F1-score over the MultinomialNB baseline, while accepting lower spam precision and 11 false positives.

The Flask integration successfully exposes the same saved active model through individual and bulk prediction routes, and the dashboard presents its outputs and approved evaluation results. The system is suitable for academic demonstration, provided its fixed-dataset limitations and non-production status are made clear.

## 11. Future improvements

- Evaluate on a separately collected, time-separated dataset without changing the approved test results.
- Add browser-based automated tests for desktop, tablet, and mobile layouts.
- Assess probability calibration separately from classification performance.
- Add authenticated production deployment and operational monitoring if the prototype is ever extended beyond academic use.
- Review additional records under the documented provenance and labeling process before any separately approved retraining.

## References and project sources

- Local corpus documentation: `data/sms+spam+collection/readme`, including the SMS Spam Collection v.1 provenance and recommended citation to Almeida, Gómez Hidalgo, and Yamakami.
- Scikit-learn components used by the implementation: `TfidfVectorizer`, `Pipeline`, `MultinomialNB`, `LogisticRegression`, and classification metrics.
- Flask API implementation: `app.py` and `api_services.py`.
