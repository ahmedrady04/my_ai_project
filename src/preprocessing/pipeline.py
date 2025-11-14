# src/preprocessing/pipeline.py

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Dict, Any

from src.preprocessing.arabic_normalization import clean_arabic_text

logger = logging.getLogger(__name__)


@dataclass
class ArticleRecord:
    """
    Simple representation of an article for preprocessing.
    """
    id: Optional[str]
    title: Optional[str]
    content: str
    source: Optional[str] = None
    url: Optional[str] = None
    language: Optional[str] = "ar"


@dataclass
class ProcessedArticle:
    id: Optional[str]
    title_clean: Optional[str]
    content_clean: str
    source: Optional[str]
    url: Optional[str]
    language: Optional[str]


class ArticlePreprocessor:
    """
    Preprocessing pipeline for Arabic news articles.

    Responsibilities:
      - Basic cleaning / normalization
      - (optional) language detection in future
    """

    def __init__(self, assume_arabic: bool = True):
        self.assume_arabic = assume_arabic

    def preprocess(self, record: ArticleRecord) -> ProcessedArticle:
        """
        Clean and normalize the article. For now we assume input is Arabic.
        """
        title_clean = clean_arabic_text(record.title or "")
        content_clean = clean_arabic_text(record.content or "")

        # in future: run lang detection and overwrite record.language
        language = record.language or ("ar" if self.assume_arabic else None)

        return ProcessedArticle(
            id=record.id,
            title_clean=title_clean,
            content_clean=content_clean,
            source=record.source,
            url=record.url,
            language=language,
        )

    def to_dict(self, processed: ProcessedArticle) -> Dict[str, Any]:
        return {
            "id": processed.id,
            "title_clean": processed.title_clean,
            "content_clean": processed.content_clean,
            "source": processed.source,
            "url": processed.url,
            "language": processed.language,
        }


if __name__ == "__main__":
    p = ArticlePreprocessor()
    rec = ArticleRecord(
        id="1",
        title="أعلنت الحكومة اليوم عن مشروع جديد.",
        content="أعلنت الحكومة اليوم عن مشروع جديد يهدف إلى تحسين الخدمات العامة...",
        source="demo",
        url=None,
    )
    out = p.preprocess(rec)
    print(out)