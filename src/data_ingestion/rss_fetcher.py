# src/data_ingestion/rss_fetcher.py

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import feedparser

logger = logging.getLogger(__name__)


@dataclass
class RSSArticle:
    source_name: str
    title: str
    link: str
    summary: str
    published_at: Optional[datetime]


def fetch_rss_feed(source_name: str, feed_url: str, limit: int = 50) -> List[RSSArticle]:
    logger.info("Fetching RSS feed: %s (%s)", source_name, feed_url)
    parsed = feedparser.parse(feed_url)

    articles: List[RSSArticle] = []

    for entry in parsed.entries[:limit]:
        title = getattr(entry, "title", "") or ""
        link = getattr(entry, "link", "") or ""
        summary = getattr(entry, "summary", "") or getattr(entry, "description", "") or ""
        published_at = None

        if hasattr(entry, "published_parsed") and entry.published_parsed:
            published_at = datetime(*entry.published_parsed[:6])
        elif hasattr(entry, "updated_parsed") and entry.updated_parsed:
            published_at = datetime(*entry.updated_parsed[:6])

        articles.append(
            RSSArticle(
                source_name=source_name,
                title=title,
                link=link,
                summary=summary,
                published_at=published_at,
            )
        )

    logger.info("Fetched %d items from %s", len(articles), source_name)
    return articles


def load_feeds_config(config_path: str = "config/rss_feeds.json") -> List[dict]:
    config_file = Path(config_path)
    if not config_file.exists():
        logger.warning("RSS config %s not found, using built-in example feeds.", config_path)
        return [
            {
                "name": "aljazeera_all",
                "url": "https://www.aljazeera.com/xml/rss/all.xml",
                "language": "ar",
            },
            {
                "name": "alarabiya",
                "url": "https://www.alarabiya.net/tools/mrss",
                "language": "ar",
            },
        ]

    with open(config_file, "r", encoding="utf-8") as f:
        feeds = json.load(f)
    return feeds


def fetch_all_feeds(config_path: str = "config/rss_feeds.json", per_feed_limit: int = 50) -> List[RSSArticle]:
    feeds = load_feeds_config(config_path=config_path)
    all_articles: List[RSSArticle] = []

    for feed in feeds:
        name = feed.get("name", "unknown_source")
        url = feed["url"]
        articles = fetch_rss_feed(name, url, limit=per_feed_limit)
        all_articles.extend(articles)

    return all_articles


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    items = fetch_all_feeds()
    print(f"Fetched {len(items)} items")
    if items:
        print(items[0])