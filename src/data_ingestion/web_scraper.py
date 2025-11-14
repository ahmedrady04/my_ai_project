# src/data_ingestion/web_scraper.py

from __future__ import annotations

import logging
from typing import Optional

import requests
from bs4 import BeautifulSoup


logger = logging.getLogger(__name__)


def fetch_article_content(url: str, timeout: int = 10) -> Optional[str]:
    """
    Very simple generic page scraper:
    - Fetch HTML
    - Try <article> tag first
    - Fallback to all <p> tags
    This is not site-specific; for production you may want
    custom extractors per domain.
    """
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; ArabicMisinfoBot/0.1)"
        }
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
    except Exception as e:
        logger.warning("Failed to fetch URL %s: %s", url, e)
        return None

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove scripts/styles
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    # Try <article>
    article_tag = soup.find("article")
    if article_tag:
        text = article_tag.get_text(separator=" ", strip=True)
        if text:
            return text

    # Fallback: concatenate all <p>
    paragraphs = [p.get_text(separator=" ", strip=True) for p in soup.find_all("p")]
    paragraphs = [p for p in paragraphs if p]
    if paragraphs:
        return "\n".join(paragraphs)

    # Fallback: full body text
    body = soup.body
    if body:
        return body.get_text(separator=" ", strip=True)

    return None