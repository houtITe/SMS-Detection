"""Shared SMS text cleaning helpers that preserve Khmer Unicode characters."""

from __future__ import annotations

import re


URL_TOKEN = "__url__"
NUMBER_TOKEN = "__num__"

_TRAILING_URL_PUNCTUATION = ".,!?;:)'\"]"
_URL_PATTERN = re.compile(
    r"(?:(?:https?://|ftp://|www\.)[^\s<>\"{}|\\^`\[\]]+"
    r"|\b[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)+"
    r"\.(?:com|net|org|edu|gov|biz|info|io|co|uk|kh|ly|me|tv|cc|app|xyz|top|site|online|link|click)"
    r"(?:/[^\s<>\"{}|\\^`\[\]]*)?)",
    re.IGNORECASE,
)
_NUMBER_PATTERN = re.compile(r"[0-9]+(?:[.,:/-][0-9]+)*")


def _replace_url_match(match: re.Match[str]) -> str:
    """Replace a matched URL with URL_TOKEN while keeping trailing punctuation."""
    matched_text = match.group(0)
    stripped_text = matched_text.rstrip(_TRAILING_URL_PUNCTUATION)
    trailing_punctuation = matched_text[len(stripped_text) :]
    if not stripped_text:
        return matched_text
    return f" {URL_TOKEN}{trailing_punctuation} "


def clean_sms_text(text: str) -> str:
    """Lowercase text and normalize URLs and ASCII numbers while keeping Khmer intact."""
    if not isinstance(text, str):
        raise TypeError("SMS text must be a string.")

    cleaned = text.lower()
    cleaned = _URL_PATTERN.sub(_replace_url_match, cleaned)
    cleaned = _NUMBER_PATTERN.sub(f" {NUMBER_TOKEN} ", cleaned)
    return " ".join(cleaned.split())
