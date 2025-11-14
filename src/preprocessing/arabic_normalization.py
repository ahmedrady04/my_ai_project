# src/preprocessing/arabic_normalization.py

import re
from typing import List

from bs4 import BeautifulSoup


# Arabic diacritics (harakat) and tatweel
HARAKAT_PATTERN = re.compile(r"[\u0617-\u061A\u064B-\u0652]")
TATWEEL_CHAR = "\u0640"


def strip_html(text: str) -> str:
    """Remove HTML tags using BeautifulSoup if present."""
    if "<" in text and ">" in text:
        try:
            soup = BeautifulSoup(text, "html.parser")
            return soup.get_text(separator=" ")
        except Exception:
            # Fallback: naive tag removal
            return re.sub(r"<[^>]+>", " ", text)
    return text


def normalize_arabic_letters(text: str) -> str:
    """
    Normalize different Arabic letter variants to reduce sparsity.
    - Alef variants to bare Alef
    - Ya / Alif Maqsura
    - Ta marbuta
    """
    text = re.sub("[إأآا]", "ا", text)      # Alef
    text = re.sub("ى", "ي", text)          # Alif maqsura to Ya
    text = re.sub("ؤ", "ء", text)
    text = re.sub("ئ", "ء", text)
    text = re.sub("ة", "ه", text)          # Ta marbuta to Ha (common choice)
    return text


def remove_diacritics(text: str) -> str:
    """Remove Arabic diacritics (harakat)."""
    return re.sub(HARAKAT_PATTERN, "", text)


def remove_tatweel(text: str) -> str:
    """Remove tatweel (kashida) character."""
    return text.replace(TATWEEL_CHAR, "")


def normalize_punctuation(text: str) -> str:
    """Unify punctuation and remove some noise."""
    # Replace different hyphens and quotes with simple ones
    text = re.sub(r"[“”«»]", '"', text)
    text = re.sub(r"[–—−]", "-", text)
    # Normalize multiple spaces
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_arabic_text(text: str) -> str:
    """
    Full cleaning pipeline for Arabic text:
    - Strip HTML
    - Remove diacritics & tatweel
    - Normalize letters & punctuation
    - Lowercase (affects only non-Arabic characters)
    """
    if text is None:
        return ""

    text = str(text)
    text = strip_html(text)
    text = remove_diacritics(text)
    text = remove_tatweel(text)
    text = normalize_arabic_letters(text)
    text = normalize_punctuation(text)
    text = text.lower()  # safe; Arabic letters unaffected
    return text


def batch_clean_text(texts: List[str]) -> List[str]:
    """Apply clean_arabic_text to a list of texts."""
    return [clean_arabic_text(t) for t in texts]