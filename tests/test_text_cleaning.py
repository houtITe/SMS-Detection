"""Unit and serialization tests for SMS text cleaning."""

from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from text_cleaning import NUMBER_TOKEN, URL_TOKEN, clean_sms_text


def test_clean_sms_text_lowercases_english_and_normalizes_whitespace():
    raw_text = "  FREE   Prize!\nCall   NOW  "
    assert clean_sms_text(raw_text) == "free prize! call now"


def test_clean_sms_text_replaces_urls_before_numbers():
    raw_text = "Claim at https://example.com/win/1234 or www.prize.org/42."
    cleaned = clean_sms_text(raw_text)

    assert cleaned == f"claim at {URL_TOKEN} or {URL_TOKEN}."
    assert "1234" not in cleaned
    assert "42" not in cleaned


def test_clean_sms_text_replaces_numbers_with_token():
    raw_text = "Call 0800-123-456 to win $1,250.50 in 24 hours!"
    cleaned = clean_sms_text(raw_text)

    assert cleaned == (
        f"call {NUMBER_TOKEN} to win $ {NUMBER_TOKEN} in {NUMBER_TOKEN} hours!"
    )


def test_clean_sms_text_preserves_khmer_characters_and_mixed_content():
    khmer_message = "សូមអរគុណ! ការបញ្ជាទិញលេខ 1234 បានផ្ញើតាម https://shop.example.kh/track ហើយ។"
    cleaned = clean_sms_text(khmer_message)

    assert "សូមអរគុណ!" in cleaned
    assert "ការបញ្ជាទិញលេខ" in cleaned
    assert "បានផ្ញើតាម" in cleaned
    assert "ហើយ។" in cleaned
    assert URL_TOKEN in cleaned
    assert NUMBER_TOKEN in cleaned
    assert "1234" not in cleaned
    assert "https://" not in cleaned


def test_clean_sms_text_preserves_khmer_diacritics_and_coeng():
    khmer_phrase = "ស្ត្រី និង បុរស ខ្មែរ ថ្ងៃនេះ"
    assert clean_sms_text(khmer_phrase) == khmer_phrase


def test_clean_sms_text_rejects_non_string_input():
    with pytest.raises(TypeError, match="string"):
        clean_sms_text(None)  # type: ignore[arg-type]


def test_pipeline_using_clean_sms_text_saves_and_reloads(tmp_path: Path):
    training_texts = [
        "Congratulations! Claim 1000 USD at https://scam.example.com/1",
        "URGENT win 500 now visit www.fake-prize.net",
        "ឈ្នះរង្វាន់ 500 ដុល្លារ ចុច https://fake.example.kh/claim",
        "Hey are we still meeting for lunch at 12?",
        "Your order 8821 was delivered today.",
        "សួស្តី! ថ្ងៃនេះយើងជួបគ្នាម៉ោង 5 ល្ងាចនៅហាងកាហ្វេ។",
    ]
    training_labels = ["spam", "spam", "spam", "ham", "ham", "ham"]

    pipeline = Pipeline(
        [
            (
                "features",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=1,
                    lowercase=False,
                    preprocessor=clean_sms_text,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(training_texts, training_labels)

    model_path = tmp_path / "char_pipeline.joblib"
    joblib.dump(pipeline, model_path)
    reloaded_pipeline = joblib.load(model_path)

    probe_messages = [
        "Win 999 now at https://scam.example.com/99",
        "សួស្តី ជួបគ្នាម៉ោង 6 ល្ងាច",
    ]
    assert reloaded_pipeline.predict(probe_messages).tolist() == (
        pipeline.predict(probe_messages).tolist()
    )
    reloaded_probs = reloaded_pipeline.predict_proba(probe_messages)
    original_probs = pipeline.predict_proba(probe_messages)
    for reloaded_row, original_row in zip(reloaded_probs, original_probs, strict=True):
        assert reloaded_row.tolist() == pytest.approx(original_row.tolist())
