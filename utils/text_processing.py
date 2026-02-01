"""
Text processing utilities for cleaning and transforming text data.
"""

import re
from typing import Optional


def remove_html_tags(text: str) -> str:
    """
    Remove HTML tags from text.

    Args:
        text: Text containing HTML tags

    Returns:
        Text with HTML tags removed
    """
    return re.sub(r"<.*?>", "", text)


def clean_text(text: str, remove_html: bool = True) -> str:
    """
    Clean text by removing HTML tags and normalizing whitespace.

    Args:
        text: Text to clean
        remove_html: Whether to remove HTML tags

    Returns:
        Cleaned text
    """
    if not text:
        return ""

    if remove_html:
        text = remove_html_tags(text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def remove_doc_headers(text: str, headers: list = None) -> str:
    """
    Remove common documentation headers from text.

    Args:
        text: Text containing headers
        headers: List of headers to remove (uses defaults if None)

    Returns:
        Text with headers removed
    """
    if headers is None:
        headers = [
            '<h1 data-id="summary">Summary</h1>',
            '<h1 data-id="content">Content</h1>',
            '<h1 data-id="version">Version</h1>',
        ]

    for header in headers:
        text = text.replace(header, '')

    return text


# Alias for backward compatibility
remove_oracle_headers = remove_doc_headers


def extract_json_from_text(text: str) -> Optional[str]:
    """
    Extract JSON object from text that may contain markdown or other formatting.

    Args:
        text: Text potentially containing JSON

    Returns:
        Extracted JSON string or None if not found
    """
    # Try to find JSON in markdown code blocks
    if "```json" in text:
        try:
            return text.split("```json")[1].split("```")[0].strip()
        except IndexError:
            pass
    elif "```" in text:
        try:
            return text.split("```")[1].split("```")[0].strip()
        except IndexError:
            pass

    # Try to find raw JSON object
    start_idx = text.find("{")
    end_idx = text.rfind("}") + 1

    if start_idx != -1 and end_idx > 0:
        return text[start_idx:end_idx]

    return None


def truncate_text(text: str, max_length: int, suffix: str = "...") -> str:
    """
    Truncate text to a maximum length, adding a suffix if truncated.

    Args:
        text: Text to truncate
        max_length: Maximum length including suffix
        suffix: Suffix to add when truncating

    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text

    return text[:max_length - len(suffix)] + suffix
