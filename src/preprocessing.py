"""Text cleaning and language filtering utilities for raw corpus documents."""

import re
import unicodedata

from bs4 import BeautifulSoup
from langdetect import DetectorFactory, LangDetectException, detect

DetectorFactory.seed = 0


def strip_html(text: str | None) -> str:
    """Remove HTML tags from text using BeautifulSoup.

    Args:
        text: Raw input text that may contain HTML markup.

    Returns:
        Plain text with HTML tags stripped, or empty string if input is empty.
    """
    if not text:
        return ""
    return BeautifulSoup(text, "html.parser").get_text()


def normalize_unicode(text: str | None) -> str:
    """Normalize Unicode characters using NFKC normalization.

    Args:
        text: Input string with potential ligatures or non-standard spacing.

    Returns:
        NFKC-normalized string, or empty string if input is empty.
    """
    if not text:
        return ""
    return unicodedata.normalize("NFKC", text)


def clean_whitespace(text: str | None) -> str:
    """Collapse repeated spaces and excessive newlines, trimming edges.

    Args:
        text: Input string with irregular whitespace.

    Returns:
        Cleaned string with normalized spaces and paragraph breaks.
    """
    if not text:
        return ""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_english(text: str | None) -> bool:
    """Check whether the given text is detected as English.

    Args:
        text: Input string to inspect (uses up to the first 1,000 characters).

    Returns:
        ``True`` if detected as English (``"en"``), otherwise ``False``.
    """
    if not text or not text.strip():
        return False
    try:
        return detect(text[:1000]) == "en"
    except LangDetectException:
        return False


def clean_text(text: str | None) -> str | None:
    """Run the full cleaning pipeline and filter out non-English or empty texts.

    Args:
        text: Raw document string.

    Returns:
        Cleaned English text, or ``None`` if empty or non-English.
    """
    cleaned = strip_html(text)
    cleaned = normalize_unicode(cleaned)
    cleaned = clean_whitespace(cleaned)
    if not cleaned or not is_english(cleaned):
        return None
    return cleaned
