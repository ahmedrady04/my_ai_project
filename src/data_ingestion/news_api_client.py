# src/data_ingestion/news_api_client.py

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Dict, Any

import requests

logger = logging.getLogger(__name__)


@dataclass
class APIArticle:
    source_name: str
    title: str
    content: str
    url: Optional[str]
    published_at: Optional[datetime]


class NewsAPIClient:
    def __init__(self, base_url: str, api_key: str | None = None, timeout: int = 15):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _build_headers(self) -> Dict[str, str]:
        headers = {
            "User-Agent": "ArabicMisinfoDetector/0.1",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["X-Api-Key"] = self.api_key
        return headers

    def _parse_articles(self, data: Dict[str, Any]) -> List[APIArticle]:
        articles: List[APIArticle] = []
        for item in data.get("articles", []):
            title = item.get("title") or ""
            content = item.get("content") or item.get("description") or ""
            url = item.get("url")
            source_name = (item.get("source") or {}).get("name", "api_source")

            published_at_raw = item.get("publishedAt")
            published_at = None
            if published_at_raw:
                try:
                    published_at = datetime.fromisoformat(
                        published_at_raw.replace("Z", "+00:00")
                    )
                except Exception:
                    published_at = None

            articles.append(
                APIArticle(
                    source_name=source_name,
                    title=title,
                    content=content,
                    url=url,
                    published_at=published_at,
                )
            )

        return articles

    def fetch_arabic_news(
        self,
        query: Optional[str] = None,
        language: str = "ar",
        page_size: int = 50,
    ) -> List[APIArticle]:
        params: Dict[str, Any] = {
            "language": language,
            "pageSize": page_size,
        }
        if query:
            params["q"] = query

        url = f"{self.base_url}/v2/everything"
        logger.info("Calling News API: %s", url)

        resp = requests.get(
            url,
            headers=self._build_headers(),
            params=params,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return self._parse_articles(data)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    client = NewsAPIClient(
        base_url="https://newsapi.org",
        api_key="YOUR_API_KEY_HERE",
    )
    arts = client.fetch_arabic_news(query="الانتخابات")
    print(f"Fetched {len(arts)} articles")
    if arts:
        print(arts[0])