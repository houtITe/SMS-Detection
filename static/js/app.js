"use strict";

const DATASET_CLASS_COUNTS = Object.freeze({
    totalMessages: 5169,
    hamMessages: 4516,
    spamMessages: 653
});

const API_ENDPOINTS = Object.freeze({
    health: "/api/health",
    predict: "/api/predict",
    predictBulk: "/api/predict/bulk",
    metrics: "/api/metrics"
});

const API_REQUEST_TIMEOUT_MS = 12000;
const MAX_BULK_MESSAGES = 100;
const numberFormatter = new Intl.NumberFormat("en-US");
const percentageFormatter = new Intl.NumberFormat("en-US", {
    maximumFractionDigits: 1,
    style: "percent"
});

class ApiResponseError extends Error {
    constructor(message, statusCode) {
        super(message);
        this.name = "ApiResponseError";
        this.statusCode = statusCode;
    }
}

document.addEventListener("DOMContentLoaded", initializeDashboard);

function initializeDashboard() {
    const elements = getDashboardElements();

    renderDatasetSummary(elements);
    setupMessageScanner(elements);
    setupBulkMessageScanner(elements);
    setupNavigation(elements);
    setupDashboardEntranceAnimation();
    setupNetworkBackground();

    refreshServiceStatus(elements);
    loadEvaluationMetrics(elements);
}

function getDashboardElements() {
    return {
        appShell: document.querySelector(".app-shell"),
        sidebar: document.getElementById("sidebar"),
        navigationToggle: document.getElementById("navigation-toggle"),
        navigationBackdrop: document.getElementById("navigation-backdrop"),
        navigationLinks: Array.from(document.querySelectorAll(".nav-link")),
        pageTitle: document.getElementById("current-page-title"),
        backendStatus: document.getElementById("backend-status"),
        backendStatusText: document.getElementById("backend-status-text"),
        modelStatus: document.getElementById("model-status"),
        modelStatusText: document.getElementById("model-status-text"),
        heroModelStatus: document.getElementById("hero-model-status"),
        heroModelDot: document.getElementById("hero-model-dot"),
        sidebarModelDot: document.getElementById("sidebar-model-dot"),
        smsForm: document.getElementById("sms-form"),
        smsInput: document.getElementById("sms-input"),
        characterCounter: document.getElementById("character-counter"),
        inputError: document.getElementById("input-error"),
        analyzeButton: document.getElementById("analyze-button"),
        analyzeButtonLabel: document.getElementById("analyze-button-label"),
        analyzeButtonIcon: document.getElementById("analyze-button-icon"),
        buttonSpinner: document.getElementById("button-spinner"),
        clearButton: document.getElementById("clear-button"),
        analysisStatus: document.getElementById("analysis-status"),
        predictionResult: document.getElementById("prediction-result"),
        scannerPanel: document.querySelector(".scanner-panel"),
        sampleButtons: Array.from(document.querySelectorAll("[data-sample-message]")),
        bulkSmsForm: document.getElementById("bulk-sms-form"),
        bulkSmsInput: document.getElementById("bulk-sms-input"),
        bulkInputCount: document.getElementById("bulk-input-count"),
        bulkInputError: document.getElementById("bulk-input-error"),
        bulkAnalyzeButton: document.getElementById("bulk-analyze-button"),
        bulkAnalyzeButtonLabel: document.getElementById("bulk-analyze-button-label"),
        bulkAnalyzeButtonIcon: document.getElementById("bulk-analyze-button-icon"),
        bulkButtonSpinner: document.getElementById("bulk-button-spinner"),
        bulkClearButton: document.getElementById("bulk-clear-button"),
        bulkAnalysisStatus: document.getElementById("bulk-analysis-status"),
        bulkAnalysisStatusText: document.getElementById("bulk-analysis-status-text"),
        bulkResults: document.getElementById("bulk-results"),
        bulkTotalCount: document.getElementById("bulk-total-count"),
        bulkSpamCount: document.getElementById("bulk-spam-count"),
        bulkHamCount: document.getElementById("bulk-ham-count"),
        bulkFailedCount: document.getElementById("bulk-failed-count"),
        bulkProcessingSummary: document.getElementById("bulk-processing-summary"),
        bulkFilterButtons: Array.from(document.querySelectorAll("[data-bulk-filter]")),
        bulkResultsBody: document.getElementById("bulk-results-body"),
        bulkScannerPanel: document.querySelector(".bulk-scanner-panel"),
        bulkPredictions: [],
        datasetTotal: document.getElementById("dataset-total"),
        datasetHam: document.getElementById("dataset-ham"),
        datasetSpam: document.getElementById("dataset-spam"),
        overviewAccuracy: document.getElementById("overview-accuracy"),
        metricAccuracy: document.getElementById("metric-accuracy"),
        metricPrecision: document.getElementById("metric-precision"),
        metricRecall: document.getElementById("metric-recall"),
        metricF1: document.getElementById("metric-f1"),
        evaluationSourceText: document.getElementById("evaluation-source-text"),
        analyticsError: document.getElementById("analytics-error"),
        testSplitCount: document.getElementById("test-split-count"),
        matrixHamHam: document.getElementById("matrix-ham-ham"),
        matrixHamSpam: document.getElementById("matrix-ham-spam"),
        matrixSpamHam: document.getElementById("matrix-spam-ham"),
        matrixSpamSpam: document.getElementById("matrix-spam-spam"),
        distributionTotal: document.getElementById("distribution-total"),
        distributionBar: document.getElementById("distribution-bar"),
        distributionHamBar: document.getElementById("distribution-ham-bar"),
        distributionSpamBar: document.getElementById("distribution-spam-bar"),
        distributionHamCount: document.getElementById("distribution-ham-count"),
        distributionSpamCount: document.getElementById("distribution-spam-count"),
        distributionHamPercent: document.getElementById("distribution-ham-percent"),
        distributionSpamPercent: document.getElementById("distribution-spam-percent")
    };
}

function renderDatasetSummary(elements) {
    elements.datasetTotal.textContent = numberFormatter.format(
        DATASET_CLASS_COUNTS.totalMessages
    );
    elements.datasetHam.textContent = numberFormatter.format(
        DATASET_CLASS_COUNTS.hamMessages
    );
    elements.datasetSpam.textContent = numberFormatter.format(
        DATASET_CLASS_COUNTS.spamMessages
    );

    const hamShare = DATASET_CLASS_COUNTS.hamMessages / DATASET_CLASS_COUNTS.totalMessages;
    const spamShare = DATASET_CLASS_COUNTS.spamMessages / DATASET_CLASS_COUNTS.totalMessages;

    elements.distributionTotal.textContent = numberFormatter.format(
        DATASET_CLASS_COUNTS.totalMessages
    );
    elements.distributionHamCount.textContent = numberFormatter.format(
        DATASET_CLASS_COUNTS.hamMessages
    );
    elements.distributionSpamCount.textContent = numberFormatter.format(
        DATASET_CLASS_COUNTS.spamMessages
    );
    elements.distributionHamPercent.textContent = percentageFormatter.format(hamShare);
    elements.distributionSpamPercent.textContent = percentageFormatter.format(spamShare);
    elements.distributionHamBar.style.width = `${hamShare * 100}%`;
    elements.distributionSpamBar.style.width = `${spamShare * 100}%`;
    elements.distributionBar.setAttribute(
        "aria-label",
        `Cleaned dataset distribution: ${numberFormatter.format(DATASET_CLASS_COUNTS.hamMessages)} ham messages and ${numberFormatter.format(DATASET_CLASS_COUNTS.spamMessages)} spam messages.`
    );
}

async function refreshServiceStatus(elements) {
    setBackendStatus(elements, "checking", "Checking backend");
    setModelStatus(elements, "checking", "Checking model");

    try {
        const healthStatus = await requestApiJson(API_ENDPOINTS.health);
        const backendIsRunning = healthStatus.api_status === "running";
        const modelIsLoaded = healthStatus.model_status === "loaded";

        setBackendStatus(
            elements,
            backendIsRunning ? "online" : "offline",
            backendIsRunning ? "Backend connected" : "Backend unavailable"
        );
        setModelStatus(
            elements,
            modelIsLoaded ? "loaded" : "unavailable",
            modelIsLoaded ? "AI model ready" : "AI model unavailable"
        );
        elements.heroModelStatus.textContent = modelIsLoaded
            ? "Model is ready"
            : "Model unavailable";
    } catch (error) {
        setBackendStatus(elements, "offline", "Backend unavailable");
        setModelStatus(elements, "unavailable", "AI model unavailable");
        elements.heroModelStatus.textContent = "Connection unavailable";
    }
}

function setBackendStatus(elements, status, message) {
    elements.backendStatus.dataset.status = status;
    elements.backendStatusText.textContent = message;
}

function setModelStatus(elements, status, message) {
    elements.modelStatus.dataset.status = status;
    elements.modelStatusText.textContent = message;
    elements.heroModelDot.className = `status-dot ${getModelDotClass(status)}`;
    elements.sidebarModelDot.className = `status-dot ${getModelDotClass(status)}`;
}

function updateServiceStatusAfterApiFailure(elements, error) {
    if (error instanceof ApiResponseError && error.statusCode === 503) {
        setModelStatus(elements, "unavailable", "AI model unavailable");
        elements.heroModelStatus.textContent = "Model unavailable";
        return;
    }

    if (!(error instanceof ApiResponseError) || error.statusCode === 408) {
        setBackendStatus(elements, "offline", "Backend unavailable");
        setModelStatus(elements, "unavailable", "AI model unavailable");
        elements.heroModelStatus.textContent = "Connection unavailable";
    }
}

function getModelDotClass(status) {
    if (status === "loaded") {
        return "status-dot--loaded";
    }
    if (status === "checking") {
        return "status-dot--checking";
    }
    return "status-dot--unavailable";
}

async function loadEvaluationMetrics(elements) {
    elements.evaluationSourceText.textContent = "Loading saved metrics";
    elements.analyticsError.hidden = true;

    try {
        const metricsResponse = await requestApiJson(API_ENDPOINTS.metrics);
        const evaluationMetrics = metricsResponse.evaluation_metrics;

        validateEvaluationMetrics(evaluationMetrics);
        renderEvaluationMetrics(elements, evaluationMetrics);
        renderConfusionMatrix(elements, evaluationMetrics);
        elements.evaluationSourceText.textContent = "Saved test evaluation";
    } catch (error) {
        updateServiceStatusAfterApiFailure(elements, error);
        elements.evaluationSourceText.textContent = "Metrics unavailable";
        elements.analyticsError.textContent = error instanceof ApiResponseError
            ? error.message
            : "Could not connect to the API to load evaluation metrics.";
        elements.analyticsError.hidden = false;
    }
}

function validateEvaluationMetrics(evaluationMetrics) {
    const requiredMetricNames = ["accuracy", "precision", "recall", "f1_score"];
    if (!evaluationMetrics || typeof evaluationMetrics !== "object") {
        throw new ApiResponseError("The metrics response was not valid.", 500);
    }

    for (const metricName of requiredMetricNames) {
        const metricValue = evaluationMetrics[metricName];
        if (typeof metricValue !== "number" || !Number.isFinite(metricValue)) {
            throw new ApiResponseError("The metrics response was incomplete.", 500);
        }
    }

    const confusionMatrix = evaluationMetrics.confusion_matrix;
    if (
        !Array.isArray(confusionMatrix) ||
        confusionMatrix.length !== 2 ||
        confusionMatrix.some((row) => !Array.isArray(row) || row.length !== 2) ||
        evaluationMetrics.confusion_matrix_labels?.[0] !== "ham" ||
        evaluationMetrics.confusion_matrix_labels?.[1] !== "spam"
    ) {
        throw new ApiResponseError("The saved confusion matrix was not valid.", 500);
    }
}

function renderEvaluationMetrics(elements, evaluationMetrics) {
    elements.overviewAccuracy.textContent = percentageFormatter.format(
        evaluationMetrics.accuracy
    );
    elements.metricAccuracy.textContent = percentageFormatter.format(
        evaluationMetrics.accuracy
    );
    elements.metricPrecision.textContent = percentageFormatter.format(
        evaluationMetrics.precision
    );
    elements.metricRecall.textContent = percentageFormatter.format(
        evaluationMetrics.recall
    );
    elements.metricF1.textContent = percentageFormatter.format(
        evaluationMetrics.f1_score
    );

    [
        elements.overviewAccuracy,
        elements.metricAccuracy,
        elements.metricPrecision,
        elements.metricRecall,
        elements.metricF1
    ].forEach(animateMetricValue);
}

function animateMetricValue(element) {
    element.classList.remove("metric-value--updated");
    window.requestAnimationFrame(() => {
        element.classList.add("metric-value--updated");
    });
}

function renderConfusionMatrix(elements, evaluationMetrics) {
    const [
        [hamCorrectCount, hamIncorrectCount],
        [spamMissedCount, spamCorrectCount]
    ] = evaluationMetrics.confusion_matrix;
    const testMessageCount = hamCorrectCount
        + hamIncorrectCount
        + spamMissedCount
        + spamCorrectCount;

    elements.matrixHamHam.textContent = numberFormatter.format(hamCorrectCount);
    elements.matrixHamSpam.textContent = numberFormatter.format(hamIncorrectCount);
    elements.matrixSpamHam.textContent = numberFormatter.format(spamMissedCount);
    elements.matrixSpamSpam.textContent = numberFormatter.format(spamCorrectCount);
    elements.testSplitCount.textContent = `TEST SPLIT · ${numberFormatter.format(testMessageCount)} MESSAGES`;
}

function setupMessageScanner(elements) {
    elements.smsForm.addEventListener("submit", (event) => {
        event.preventDefault();
        analyzeSmsMessage(elements);
    });

    elements.smsInput.addEventListener("input", () => {
        updateCharacterCounter(elements);
        clearInputError(elements);
    });

    elements.smsInput.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
            event.preventDefault();
            elements.smsForm.requestSubmit();
        }
    });

    elements.clearButton.addEventListener("click", () => {
        elements.smsInput.value = "";
        updateCharacterCounter(elements);
        clearInputError(elements);
        elements.analysisStatus.hidden = true;
        elements.predictionResult.hidden = true;
        elements.predictionResult.replaceChildren();
        elements.smsInput.focus();
    });

    for (const sampleButton of elements.sampleButtons) {
        sampleButton.addEventListener("click", () => {
            elements.smsInput.value = sampleButton.dataset.sampleMessage;
            updateCharacterCounter(elements);
            clearInputError(elements);
            elements.smsInput.focus();
        });
    }

    updateCharacterCounter(elements);
}

function setupBulkMessageScanner(elements) {
    if (!elements.bulkSmsForm || !elements.bulkSmsInput) {
        return;
    }

    elements.bulkSmsForm.addEventListener("submit", (event) => {
        event.preventDefault();
        analyzeBulkSmsMessages(elements);
    });

    elements.bulkSmsInput.addEventListener("input", () => {
        updateBulkMessageCount(elements);
        clearBulkInputError(elements);
    });

    elements.bulkClearButton.addEventListener("click", () => {
        elements.bulkSmsInput.value = "";
        updateBulkMessageCount(elements);
        clearBulkInputError(elements);
        elements.bulkAnalysisStatus.hidden = true;
        elements.bulkResults.hidden = true;
        elements.bulkResultsBody.replaceChildren();
        setBulkResultFilter(elements, "all");
        elements.bulkSmsInput.focus();
    });

    for (const filterButton of elements.bulkFilterButtons) {
        filterButton.addEventListener("click", () => {
            setBulkResultFilter(elements, filterButton.dataset.bulkFilter);
        });
    }

    updateBulkMessageCount(elements);
}

async function analyzeBulkSmsMessages(elements) {
    if (elements.bulkAnalyzeButton.disabled) {
        return;
    }

    const smsMessageTexts = getBulkSmsMessages(elements.bulkSmsInput.value);
    if (!smsMessageTexts.length) {
        showBulkInputError(elements, "Enter a message before starting the analysis.");
        elements.bulkSmsInput.focus();
        return;
    }

    if (smsMessageTexts.length > MAX_BULK_MESSAGES) {
        showBulkInputError(
            elements,
            `Enter no more than ${numberFormatter.format(MAX_BULK_MESSAGES)} messages per batch.`
        );
        elements.bulkSmsInput.focus();
        return;
    }

    clearBulkInputError(elements);
    elements.bulkResults.hidden = true;
    elements.bulkResultsBody.replaceChildren();
    elements.bulkAnalysisStatusText.textContent = `Analyzing ${numberFormatter.format(smsMessageTexts.length)} messages...`;
    elements.bulkAnalysisStatus.hidden = false;
    setBulkAnalysisPending(elements, true);

    try {
        const predictionResponse = await requestApiJson(API_ENDPOINTS.predictBulk, {
            method: "POST",
            body: JSON.stringify({ messages: smsMessageTexts })
        });
        const validatedResponse = validateBulkPredictionResponse(
            predictionResponse,
            smsMessageTexts.length
        );
        renderBulkPredictionResults(elements, validatedResponse);
    } catch (error) {
        updateServiceStatusAfterApiFailure(elements, error);
        const errorMessage = error instanceof ApiResponseError
            ? error.message
            : "Could not connect to the bulk prediction API. Check the backend connection and try again.";
        showBulkRequestError(elements, errorMessage);
    } finally {
        elements.bulkAnalysisStatus.hidden = true;
        setBulkAnalysisPending(elements, false);
    }
}

function validateBulkPredictionResponse(predictionResponse, expectedTotal) {
    if (
        !predictionResponse ||
        typeof predictionResponse !== "object" ||
        predictionResponse.total_messages !== expectedTotal ||
        !Number.isInteger(predictionResponse.successful_predictions) ||
        !Number.isInteger(predictionResponse.failed_predictions) ||
        typeof predictionResponse.processing_time_ms !== "number" ||
        !Number.isFinite(predictionResponse.processing_time_ms) ||
        predictionResponse.processing_time_ms < 0 ||
        !Array.isArray(predictionResponse.predictions) ||
        predictionResponse.predictions.length !== expectedTotal
    ) {
        throw new ApiResponseError("The bulk prediction response was not valid.", 500);
    }

    let successfulCount = 0;
    let failedCount = 0;
    for (const [resultIndex, predictionResult] of predictionResponse.predictions.entries()) {
        if (
            !predictionResult ||
            typeof predictionResult !== "object" ||
            predictionResult.message_number !== resultIndex + 1 ||
            !(typeof predictionResult.message === "string" || predictionResult.message === null) ||
            !["success", "failed"].includes(predictionResult.status)
        ) {
            throw new ApiResponseError("The bulk prediction response was incomplete.", 500);
        }

        if (predictionResult.status === "success") {
            successfulCount += 1;
            const probabilities = predictionResult.probabilities;
            if (
                !["ham", "spam"].includes(predictionResult.prediction) ||
                !isValidProbability(probabilities?.ham) ||
                !isValidProbability(probabilities?.spam)
            ) {
                throw new ApiResponseError("A bulk prediction result was not valid.", 500);
            }
        } else {
            failedCount += 1;
            if (
                !predictionResult.error ||
                typeof predictionResult.error.code !== "string" ||
                typeof predictionResult.error.message !== "string"
            ) {
                throw new ApiResponseError("A bulk input error was not described.", 500);
            }
        }
    }

    if (
        predictionResponse.successful_predictions !== successfulCount ||
        predictionResponse.failed_predictions !== failedCount ||
        successfulCount + failedCount !== expectedTotal
    ) {
        throw new ApiResponseError("The bulk prediction summary did not match its results.", 500);
    }

    return predictionResponse;
}

function setBulkAnalysisPending(elements, isPending) {
    elements.bulkAnalyzeButton.disabled = isPending;
    elements.bulkAnalyzeButton.setAttribute("aria-busy", String(isPending));
    elements.bulkClearButton.disabled = isPending;
    elements.bulkSmsInput.disabled = isPending;
    elements.bulkButtonSpinner.hidden = !isPending;
    elements.bulkAnalyzeButtonIcon.hidden = isPending;
    elements.bulkAnalyzeButtonLabel.textContent = isPending
        ? "Analyzing..."
        : "Analyze all";
    elements.bulkScannerPanel.classList.toggle("is-scanning", isPending);
}

function renderBulkPredictionResults(elements, predictionResponse) {
    const predictions = predictionResponse.predictions;
    const spamCount = predictions.filter(
        (predictionResult) => predictionResult.status === "success"
            && predictionResult.prediction === "spam"
    ).length;
    const hamCount = predictions.filter(
        (predictionResult) => predictionResult.status === "success"
            && predictionResult.prediction === "ham"
    ).length;

    elements.bulkTotalCount.textContent = numberFormatter.format(
        predictionResponse.total_messages
    );
    elements.bulkSpamCount.textContent = numberFormatter.format(spamCount);
    elements.bulkHamCount.textContent = numberFormatter.format(hamCount);
    elements.bulkFailedCount.textContent = numberFormatter.format(
        predictionResponse.failed_predictions
    );
    elements.bulkProcessingSummary.textContent =
        `${numberFormatter.format(predictionResponse.successful_predictions)} classified, `
        + `${numberFormatter.format(predictionResponse.failed_predictions)} failed · `
        + `${numberFormatter.format(predictionResponse.processing_time_ms)} ms`;
    elements.bulkResults.dataset.filter = "all";
    elements.bulkPredictions = predictions;
    for (const filterButton of elements.bulkFilterButtons) {
        filterButton.setAttribute(
            "aria-pressed",
            String(filterButton.dataset.bulkFilter === "all")
        );
    }
    renderBulkResultsTable(elements, predictions);
    elements.bulkResults.hidden = false;
}

function setBulkResultFilter(elements, filter) {
    const activeFilter = ["all", "spam", "ham"].includes(filter) ? filter : "all";
    elements.bulkResults.dataset.filter = activeFilter;
    for (const filterButton of elements.bulkFilterButtons) {
        filterButton.setAttribute(
            "aria-pressed",
            String(filterButton.dataset.bulkFilter === activeFilter)
        );
    }

    renderBulkResultsTable(
        elements,
        elements.bulkPredictions
    );
}

function renderBulkResultsTable(elements, predictions) {
    const activeFilter = elements.bulkResults.dataset.filter || "all";
    const visiblePredictions = predictions.filter(
        (predictionResult) => activeFilter === "all"
            || (
                predictionResult.status === "success"
                && predictionResult.prediction === activeFilter
            )
    );
    elements.bulkResultsBody.replaceChildren();

    if (visiblePredictions.length === 0) {
        const emptyRow = document.createElement("tr");
        const emptyCell = document.createElement("td");
        emptyCell.className = "bulk-empty-cell";
        emptyCell.colSpan = 6;
        emptyCell.textContent = `No ${activeFilter === "all" ? "" : `${activeFilter} `}results to show.`;
        emptyRow.append(emptyCell);
        elements.bulkResultsBody.append(emptyRow);
        return;
    }

    for (const predictionResult of visiblePredictions) {
        const tableRow = document.createElement("tr");
        tableRow.append(
            createBulkTableCell(String(predictionResult.message_number), "bulk-message-number"),
            createBulkMessageCell(predictionResult.message),
            createBulkPredictionCell(predictionResult),
            createBulkProbabilityCell(predictionResult, "spam"),
            createBulkProbabilityCell(predictionResult, "ham"),
            createBulkStatusCell(predictionResult)
        );
        elements.bulkResultsBody.append(tableRow);
    }
}

function createBulkTableCell(text, className = "") {
    const tableCell = document.createElement("td");
    tableCell.textContent = text;
    if (className) {
        tableCell.className = className;
    }
    return tableCell;
}

function createBulkMessageCell(message) {
    const previewCell = createBulkTableCell("", "bulk-message-preview");
    const messagePreview = typeof message === "string" && message.trim()
        ? message
        : typeof message === "string"
            ? "Empty message"
            : "Non-text input";
    previewCell.textContent = messagePreview;
    if (typeof message === "string" && message) {
        previewCell.title = message;
    }
    return previewCell;
}

function createBulkPredictionCell(predictionResult) {
    const predictionCell = document.createElement("td");
    if (predictionResult.status !== "success") {
        predictionCell.textContent = "—";
        return predictionCell;
    }

    const predictionBadge = document.createElement("span");
    predictionBadge.className = `bulk-prediction-badge bulk-prediction-badge--${predictionResult.prediction}`;
    predictionBadge.textContent = predictionResult.prediction === "spam" ? "Spam" : "Ham";
    predictionCell.append(predictionBadge);
    return predictionCell;
}

function createBulkProbabilityCell(predictionResult, category) {
    if (predictionResult.status !== "success") {
        return createBulkTableCell("—", "bulk-probability-value");
    }

    return createBulkTableCell(
        percentageFormatter.format(predictionResult.probabilities[category]),
        "bulk-probability-value"
    );
}

function createBulkStatusCell(predictionResult) {
    const statusCell = document.createElement("td");
    const statusBadge = document.createElement("span");
    statusBadge.className = predictionResult.status === "success"
        ? "bulk-status-badge bulk-status-badge--success"
        : "bulk-status-badge bulk-status-badge--failed";
    statusBadge.textContent = predictionResult.status === "success" ? "Success" : "Failed";
    statusCell.append(statusBadge);

    if (predictionResult.status === "failed") {
        const errorDetail = document.createElement("small");
        errorDetail.className = "bulk-error-detail";
        errorDetail.textContent = predictionResult.error.message;
        statusCell.append(errorDetail);
    }
    return statusCell;
}

function showBulkInputError(elements, message) {
    elements.bulkSmsInput.setAttribute("aria-invalid", "true");
    elements.bulkInputError.textContent = message;
    elements.bulkInputError.hidden = false;
}

function showBulkRequestError(elements, message) {
    elements.bulkSmsInput.removeAttribute("aria-invalid");
    elements.bulkInputError.textContent = message;
    elements.bulkInputError.hidden = false;
}

function clearBulkInputError(elements) {
    elements.bulkSmsInput.removeAttribute("aria-invalid");
    elements.bulkInputError.textContent = "";
    elements.bulkInputError.hidden = true;
}

function updateBulkMessageCount(elements) {
    const messageCount = getBulkSmsMessages(elements.bulkSmsInput.value).length;
    elements.bulkInputCount.textContent = `${numberFormatter.format(messageCount)} ${
        messageCount === 1 ? "message" : "messages"
    }`;
}

function getBulkSmsMessages(inputText) {
    return inputText
        .split(/\r?\n/)
        .map((smsMessageText) => smsMessageText.trim())
        .filter(Boolean);
}

async function analyzeSmsMessage(elements) {
    const smsMessageText = elements.smsInput.value.trim();
    if (!smsMessageText) {
        showInputError(elements, "Enter a message before starting the analysis.");
        elements.smsInput.focus();
        return;
    }

    if (elements.analyzeButton.disabled) {
        return;
    }

    clearInputError(elements);
    elements.predictionResult.hidden = true;
    elements.analysisStatus.hidden = false;
    setAnalysisPending(elements, true);

    try {
        const predictionResult = await requestApiJson(API_ENDPOINTS.predict, {
            method: "POST",
            body: JSON.stringify({ message: smsMessageText })
        });
        renderPredictionResult(elements, predictionResult);
    } catch (error) {
        updateServiceStatusAfterApiFailure(elements, error);
        const errorMessage = error instanceof ApiResponseError
            ? error.message
            : "Could not connect to the prediction API. Check the backend connection and try again.";
        renderPredictionError(elements, errorMessage);
    } finally {
        elements.analysisStatus.hidden = true;
        setAnalysisPending(elements, false);
    }
}

function setAnalysisPending(elements, isPending) {
    elements.analyzeButton.disabled = isPending;
    elements.analyzeButton.setAttribute("aria-busy", String(isPending));
    elements.buttonSpinner.hidden = !isPending;
    elements.analyzeButtonIcon.hidden = isPending;
    elements.analyzeButtonLabel.textContent = isPending
        ? "Analyzing..."
        : "Analyze message";
    elements.scannerPanel.classList.toggle("is-scanning", isPending);
}

function renderPredictionResult(elements, predictionResult) {
    const predictedCategory = predictionResult?.prediction;
    const categoryProbabilities = predictionResult?.probabilities;
    const hamProbability = categoryProbabilities?.ham;
    const spamProbability = categoryProbabilities?.spam;

    if (
        !["ham", "spam"].includes(predictedCategory) ||
        !isValidProbability(hamProbability) ||
        !isValidProbability(spamProbability)
    ) {
        throw new ApiResponseError("The prediction response was not valid.", 500);
    }

    const isSpamPrediction = predictedCategory === "spam";
    const resultPanel = elements.predictionResult;
    resultPanel.className = `prediction-result prediction-result--${predictedCategory}`;
    resultPanel.removeAttribute("role");
    resultPanel.setAttribute(
        "aria-label",
        `${predictedCategory.toUpperCase()} classification result`
    );
    resultPanel.replaceChildren();

    const resultHeading = document.createElement("div");
    resultHeading.className = "result-heading";

    const resultSymbol = document.createElement("span");
    resultSymbol.className = "result-symbol";
    resultSymbol.append(
        createIcon(isSpamPrediction ? "icon-alert" : "icon-check")
    );

    const resultTitleGroup = document.createElement("div");
    const resultEyebrow = document.createElement("div");
    resultEyebrow.className = "result-eyebrow";
    resultEyebrow.textContent = "MODEL CLASSIFICATION";

    const resultTitle = document.createElement("div");
    resultTitle.className = "result-title";
    resultTitle.textContent = predictedCategory.toUpperCase();

    resultTitleGroup.append(resultEyebrow, resultTitle);
    resultHeading.append(resultSymbol, resultTitleGroup);
    resultPanel.append(resultHeading);

    const explanation = document.createElement("p");
    explanation.className = "result-explanation";
    explanation.textContent = isSpamPrediction
        ? "The model assigned the higher likelihood to spam. Treat unexpected links and requests for personal information with caution."
        : "The model assigned the higher likelihood to ham. Continue to verify unexpected requests, even when a message appears legitimate.";
    resultPanel.append(explanation);

    const probabilityList = document.createElement("div");
    probabilityList.className = "probability-list";
    probabilityList.append(
        createProbabilityRow("Ham", hamProbability, "ham"),
        createProbabilityRow("Spam", spamProbability, "spam")
    );
    resultPanel.append(probabilityList);
    resultPanel.hidden = false;
}

function isValidProbability(probability) {
    return typeof probability === "number"
        && Number.isFinite(probability)
        && probability >= 0
        && probability <= 1;
}

function createProbabilityRow(categoryName, probability, categoryKey) {
    const probabilityRow = document.createElement("div");
    probabilityRow.className = "probability-row";

    const categoryLabel = document.createElement("span");
    categoryLabel.textContent = categoryName;

    const probabilityTrack = document.createElement("span");
    probabilityTrack.className = "probability-track";
    probabilityTrack.setAttribute("aria-hidden", "true");

    const probabilityFill = document.createElement("span");
    probabilityFill.className = `probability-fill probability-fill--${categoryKey}`;
    probabilityFill.style.width = `${probability * 100}%`;
    probabilityTrack.append(probabilityFill);

    const probabilityValue = document.createElement("strong");
    probabilityValue.className = "probability-value";
    probabilityValue.textContent = percentageFormatter.format(probability);

    probabilityRow.append(categoryLabel, probabilityTrack, probabilityValue);
    probabilityRow.setAttribute(
        "aria-label",
        `${categoryName} probability ${percentageFormatter.format(probability)}`
    );
    return probabilityRow;
}

function renderPredictionError(elements, errorMessage) {
    const resultPanel = elements.predictionResult;
    resultPanel.className = "prediction-result prediction-result--error";
    resultPanel.setAttribute("role", "alert");
    resultPanel.textContent = errorMessage;
    resultPanel.hidden = false;
}

function showInputError(elements, message) {
    elements.smsInput.setAttribute("aria-invalid", "true");
    elements.inputError.textContent = message;
    elements.inputError.hidden = false;
}

function clearInputError(elements) {
    elements.smsInput.removeAttribute("aria-invalid");
    elements.inputError.textContent = "";
    elements.inputError.hidden = true;
}

function updateCharacterCounter(elements) {
    const characterCount = elements.smsInput.value.length;
    elements.characterCounter.textContent = `${numberFormatter.format(characterCount)} ${
        characterCount === 1 ? "character" : "characters"
    }`;
}

function createIcon(symbolIdentifier) {
    const svgNamespace = "http://www.w3.org/2000/svg";
    const icon = document.createElementNS(svgNamespace, "svg");
    icon.classList.add("icon");
    icon.setAttribute("aria-hidden", "true");
    icon.setAttribute("focusable", "false");

    const iconReference = document.createElementNS(svgNamespace, "use");
    iconReference.setAttribute("href", `#${symbolIdentifier}`);
    icon.append(iconReference);
    return icon;
}

async function requestApiJson(endpoint, requestOptions = {}) {
    const abortController = new AbortController();
    const timeoutIdentifier = window.setTimeout(
        () => abortController.abort(),
        API_REQUEST_TIMEOUT_MS
    );
    const requestHeaders = new Headers(requestOptions.headers || {});
    requestHeaders.set("Accept", "application/json");
    if (requestOptions.body) {
        requestHeaders.set("Content-Type", "application/json");
    }

    try {
        const response = await fetch(endpoint, {
            ...requestOptions,
            headers: requestHeaders,
            signal: abortController.signal
        });
        let responseData;

        try {
            responseData = await response.json();
        } catch (error) {
            throw new ApiResponseError(
                "The API returned an unreadable response.",
                response.status
            );
        }

        if (!response.ok) {
            const errorMessage = responseData?.error?.message
                || `The API request failed with status ${response.status}.`;
            throw new ApiResponseError(errorMessage, response.status);
        }

        return responseData;
    } catch (error) {
        if (error.name === "AbortError") {
            throw new ApiResponseError(
                "The request timed out. Please try again.",
                408
            );
        }
        throw error;
    } finally {
        window.clearTimeout(timeoutIdentifier);
    }
}

function setupNavigation(elements) {
    const mobileNavigationQuery = window.matchMedia("(max-width: 900px)");
    const sectionTitles = new Map(
        elements.navigationLinks.map((navigationLink) => [
            navigationLink.dataset.section,
            navigationLink.querySelector("span").textContent
        ])
    );

    for (const navigationLink of elements.navigationLinks) {
        navigationLink.addEventListener("click", () => {
            const sectionIdentifier = navigationLink.dataset.section;
            setActiveNavigationSection(
                elements,
                sectionIdentifier,
                sectionTitles
            );
            closeMobileNavigation(elements, false);

            if (mobileNavigationQuery.matches) {
                const targetSection = document.getElementById(sectionIdentifier);
                targetSection?.querySelector("h1, h2")?.focus({ preventScroll: true });
            }
        });
    }

    elements.navigationToggle.addEventListener("click", () => {
        const navigationIsOpen = elements.appShell.classList.contains(
            "navigation-open"
        );
        if (navigationIsOpen) {
            closeMobileNavigation(elements, true);
        } else {
            openMobileNavigation(elements);
        }
    });

    elements.navigationBackdrop.addEventListener("click", () => {
        closeMobileNavigation(elements, true);
    });

    document.addEventListener("keydown", (event) => {
        if (
            event.key === "Escape"
            && elements.appShell.classList.contains("navigation-open")
        ) {
            closeMobileNavigation(elements, true);
        }
    });

    const updateSidebarInteractivity = () => {
        const navigationIsOpen = elements.appShell.classList.contains(
            "navigation-open"
        );
        if (!mobileNavigationQuery.matches && navigationIsOpen) {
            closeMobileNavigation(elements, false);
        } else {
            elements.sidebar.inert = mobileNavigationQuery.matches && !navigationIsOpen;
        }
    };

    mobileNavigationQuery.addEventListener("change", updateSidebarInteractivity);
    updateSidebarInteractivity();

    if ("IntersectionObserver" in window) {
        const sectionObserver = new IntersectionObserver(
            (observedSections) => {
                const visibleSection = observedSections
                    .filter((entry) => entry.isIntersecting)
                    .sort(
                        (firstSection, secondSection) =>
                            firstSection.boundingClientRect.top
                            - secondSection.boundingClientRect.top
                    )[0];

                if (visibleSection) {
                    setActiveNavigationSection(
                        elements,
                        visibleSection.target.id,
                        sectionTitles
                    );
                }
            },
            {
                rootMargin: "-18% 0px -65% 0px",
                threshold: 0
            }
        );

        document.querySelectorAll(".page-section").forEach((pageSection) => {
            sectionObserver.observe(pageSection);
        });
    }
}

function setActiveNavigationSection(elements, sectionIdentifier, sectionTitles) {
    for (const navigationLink of elements.navigationLinks) {
        const isCurrentSection = navigationLink.dataset.section === sectionIdentifier;
        navigationLink.classList.toggle("is-active", isCurrentSection);
        if (isCurrentSection) {
            navigationLink.setAttribute("aria-current", "location");
        } else {
            navigationLink.removeAttribute("aria-current");
        }
    }

    const sectionTitle = sectionTitles.get(sectionIdentifier);
    if (sectionTitle) {
        elements.pageTitle.textContent = sectionTitle;
    }
}

function openMobileNavigation(elements) {
    elements.sidebar.inert = false;
    elements.appShell.classList.add("navigation-open");
    elements.navigationBackdrop.hidden = false;
    elements.navigationToggle.setAttribute("aria-expanded", "true");
    elements.navigationToggle.setAttribute("aria-label", "Close navigation");
    elements.navigationToggle.querySelector("use").setAttribute("href", "#icon-close");

    const firstNavigationLink = elements.navigationLinks[0];
    if (window.matchMedia("(max-width: 900px)").matches && firstNavigationLink) {
        firstNavigationLink.focus();
    }
}

function closeMobileNavigation(elements, restoreToggleFocus) {
    elements.appShell.classList.remove("navigation-open");
    elements.navigationBackdrop.hidden = true;
    elements.navigationToggle.setAttribute("aria-expanded", "false");
    elements.navigationToggle.setAttribute("aria-label", "Open navigation");
    elements.navigationToggle.querySelector("use").setAttribute("href", "#icon-menu");

    if (restoreToggleFocus) {
        elements.navigationToggle.focus();
    }
    elements.sidebar.inert = window.matchMedia("(max-width: 900px)").matches;
}

function setupDashboardEntranceAnimation() {
    const animatedSections = document.querySelectorAll(
        ".page-section, .analytics-panel"
    );
    if (!("IntersectionObserver" in window)) {
        animatedSections.forEach((animatedSection) => {
            animatedSection.classList.add("is-entered");
            animatedSection.classList.toggle(
                "is-visible",
                animatedSection.classList.contains("analytics-panel")
            );
        });
        return;
    }

    const animationObserver = new IntersectionObserver(
        (visiblePanels, observer) => {
            for (const panelEntry of visiblePanels) {
                if (panelEntry.isIntersecting) {
                    panelEntry.target.classList.add("is-entered");
                    if (panelEntry.target.classList.contains("analytics-panel")) {
                        panelEntry.target.classList.add("is-visible");
                    }
                    observer.unobserve(panelEntry.target);
                }
            }
        },
        { threshold: 0.14 }
    );

    animatedSections.forEach((animatedSection) => {
        animationObserver.observe(animatedSection);
    });
}

function setupNetworkBackground() {
    const canvas = document.getElementById("network-canvas");
    if (!canvas) {
        return;
    }

    const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    if (reducedMotionQuery.matches) {
        return;
    }

    const context = canvas.getContext("2d");
    if (!context) {
        return;
    }

    const pointer = { x: 0, y: 0, active: false };
    const particles = [];
    let animationFrameId = 0;
    let canvasWidth = 0;
    let canvasHeight = 0;

    const getParticleCount = () => {
        if (window.innerWidth <= 600) {
            return 22;
        }
        if (window.innerWidth <= 1100) {
            return 36;
        }
        return 54;
    };

    const createParticle = () => ({
        x: Math.random() * canvasWidth,
        y: Math.random() * canvasHeight,
        radius: 0.8 + Math.random() * 1.5,
        speedX: (Math.random() - 0.5) * 0.12,
        speedY: (Math.random() - 0.5) * 0.12,
        alpha: 0.22 + Math.random() * 0.34,
        phase: Math.random() * Math.PI * 2
    });

    const resizeCanvas = () => {
        const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
        canvasWidth = window.innerWidth;
        canvasHeight = window.innerHeight;
        canvas.width = Math.round(canvasWidth * pixelRatio);
        canvas.height = Math.round(canvasHeight * pixelRatio);
        canvas.style.width = `${canvasWidth}px`;
        canvas.style.height = `${canvasHeight}px`;
        context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);

        const particleCount = getParticleCount();
        particles.length = 0;
        for (let index = 0; index < particleCount; index += 1) {
            particles.push(createParticle());
        }
    };

    const drawFrame = (timestamp) => {
        context.clearRect(0, 0, canvasWidth, canvasHeight);
        const connectionDistance = canvasWidth < 700 ? 115 : 145;

        for (const particle of particles) {
            const mouseDistanceX = pointer.x - particle.x;
            const mouseDistanceY = pointer.y - particle.y;
            const mouseDistance = Math.hypot(mouseDistanceX, mouseDistanceY);
            if (pointer.active && mouseDistance > 1 && mouseDistance < 180) {
                const influence = (180 - mouseDistance) / 180 * 0.0025;
                particle.speedX += mouseDistanceX * influence;
                particle.speedY += mouseDistanceY * influence;
            }

            particle.speedX *= 0.995;
            particle.speedY *= 0.995;
            particle.x += particle.speedX;
            particle.y += particle.speedY;
            if (particle.x < -10) particle.x = canvasWidth + 10;
            if (particle.x > canvasWidth + 10) particle.x = -10;
            if (particle.y < -10) particle.y = canvasHeight + 10;
            if (particle.y > canvasHeight + 10) particle.y = -10;
        }

        for (let firstIndex = 0; firstIndex < particles.length; firstIndex += 1) {
            const firstParticle = particles[firstIndex];
            for (let secondIndex = firstIndex + 1; secondIndex < particles.length; secondIndex += 1) {
                const secondParticle = particles[secondIndex];
                const distance = Math.hypot(
                    firstParticle.x - secondParticle.x,
                    firstParticle.y - secondParticle.y
                );
                if (distance < connectionDistance) {
                    context.strokeStyle = `rgba(83, 117, 183, ${(1 - distance / connectionDistance) * 0.16})`;
                    context.lineWidth = 0.6;
                    context.beginPath();
                    context.moveTo(firstParticle.x, firstParticle.y);
                    context.lineTo(secondParticle.x, secondParticle.y);
                    context.stroke();
                }
            }
        }

        for (const particle of particles) {
            const pulse = 0.86 + Math.sin(timestamp * 0.001 + particle.phase) * 0.14;
            context.beginPath();
            context.fillStyle = `rgba(54, 197, 240, ${particle.alpha * pulse})`;
            context.arc(particle.x, particle.y, particle.radius, 0, Math.PI * 2);
            context.fill();
        }
        animationFrameId = window.requestAnimationFrame(drawFrame);
    };

    const stopAnimation = () => {
        if (animationFrameId) {
            window.cancelAnimationFrame(animationFrameId);
            animationFrameId = 0;
        }
    };

    const startAnimation = () => {
        if (!document.hidden && !animationFrameId) {
            animationFrameId = window.requestAnimationFrame(drawFrame);
        }
    };

    resizeCanvas();
    window.addEventListener("resize", resizeCanvas, { passive: true });
    window.addEventListener("pointermove", (event) => {
        pointer.x = event.clientX;
        pointer.y = event.clientY;
        pointer.active = true;
    }, { passive: true });
    window.addEventListener("pointerleave", () => {
        pointer.active = false;
    }, { passive: true });
    document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
            stopAnimation();
        } else {
            startAnimation();
        }
    });
    startAnimation();
}
