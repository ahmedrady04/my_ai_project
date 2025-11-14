# src/preprocessing/arabic_normalization.py

import re
from typing import List

from bs4 import BeautifulSoup

HARAKAT_PATTERN = re.compile(r"[\u0617-\u061A\u064B-\u0652]")
TATWEEL_CHAR = "\u0640"


def strip_html(text: str) -> str:
    if "<" in text and ">" in text:
        try:
            soup = BeautifulSoup(text, "html.parser")
            return soup.get_text(separator=" ")
        except Exception:
            return re.sub(r"<[^>]+>", " ", text)
    return text


def normalize_arabic_letters(text: str) -> str:
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("ى", "ي", text)
    text = re.sub("ؤ", "ء", text)
    text = re.sub("ئ", "ء", text)
    text = re.sub("ة", "ه", text)
    return text


def remove_diacritics(text: str) -> str:
    return re.sub(HARAKAT_PATTERN, "", text)


def remove_tatweel(text: str) -> str:
    return text.replace(TATWEEL_CHAR, "")


def normalize_punctuation(text: str) -> str:
    text = re.sub(r"[“”«»]", '"', text)
    text = re.sub(r"[–—−]", "-", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_arabic_text(text: str) -> str:
    if text is None:
        return ""
    text = str(text)
    text = strip_html(text)
    text = remove_diacritics(text)
    text = remove_tatweel(text)
    text = normalize_arabic_letters(text)
    text = normalize_punctuation(text)
    text = text.lower()
    return text


def batch_clean_text(texts: List[str]) -> List[str]:
    return [clean_arabic_text(t) for t in texts]