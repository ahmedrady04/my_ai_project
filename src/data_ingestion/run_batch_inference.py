# src/data_ingestion/run_batch_inference.py

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Set

import requests

from src.data_ingestion.rss_fetcher import fetch_all_feeds, RSSArticle
from src.data_ingestion.web_scraper import fetch_article_content


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_processed_urls(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    with open(path, "r", encoding="utf-8") as f:
        urls = {line.strip() for line in f if line.strip()}
    return urls


def save_processed_urls(path: Path, urls: Set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for url in sorted(urls):
            f.write(url + "\n")


def build_article_text(article: RSSArticle, use_full_content: bool) -> str:
    """
    Compose full text for model input:
    - title + newline + content (summary or scraped).
    """
    title = article.title or ""
    content = article.summary or ""

    if use_full_content and article.link:
        scraped = fetch_article_content(article.link)
        if scraped:
            content = scraped

    full_text = f"{title}\n{content}".strip()
    return full_text


def send_to_api(
    api_url: str,
    article: RSSArticle,
    content: str,
    timeout: int = 15,
) -> dict:
    """
    Call FastAPI /analyze_article endpoint.
    """
    endpoint = api_url.rstrip("/") + "/analyze_article"
    payload = {
        "title": article.title,
        "content": content,
        "source": article.source_name,
        "url": article.link,
    }

    resp = requests.post(endpoint, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def run_batch(
    api_url: str,
    rss_config: str,
    processed_urls_file: str,
    use_full_content: bool,
    limit_per_feed: int,
):
    processed_path = Path(processed_urls_file)
    processed_urls = load_processed_urls(processed_path)
    logger.info("Loaded %d already processed URLs.", len(processed_urls))

    articles = fetch_all_feeds(config_path=rss_config, per_feed_limit=limit_per_feed)
    logger.info("Fetched %d RSS items from all feeds.", len(articles))

    new_count = 0
    for art in articles:
        if not art.link:
            continue

        if art.link in processed_urls:
            continue  # already processed

        full_text = build_article_text(art, use_full_content=use_full_content)
        if not full_text.strip():
            logger.info("Skipping empty article: %s", art.link)
            continue

        try:
            result = send_to_api(api_url, art, full_text)
        except Exception as e:
            logger.warning("Failed to analyze article %s: %s", art.link, e)
            continue

        new_count += 1
        processed_urls.add(art.link)

        # Log a short summary
        logger.info(
            "Analyzed [%s] label=%s risk=%.3f url=%s",
            art.source_name,
            result.get("label"),
            result.get("risk_score", 0.0),
            art.link,
        )

    save_processed_urls(processed_path, processed_urls)
    logger.info("Batch done. Newly analyzed articles: %d", new_count)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fetch Arabic news via RSS and run batch inference via FastAPI."
    )
    parser.add_argument(
        "--api_url",
        type=str,
        default="http://localhost:8000",
        help="Base URL for the FastAPI service (e.g., http://localhost:8000).",
    )
    parser.add_argument(
        "--rss_config",
        type=str,
        default="config/rss_feeds.json",
        help="Path to RSS feeds JSON config.",
    )
    parser.add_argument(
        "--processed_urls_file",
        type=str,
        default="data/processed/processed_urls.txt",
        help="File to store list of already-processed article URLs.",
    )
    parser.add_argument(
        "--use_full_content",
        action="store_true",
        help="If set, try to scrape full article content from the article URL.",
    )
    parser.add_argument(
        "--limit_per_feed",
        type=int,
        default=30,
        help="Max number of items to fetch per feed per run.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_batch(
        api_url=args.api_url,
        rss_config=args.rss_config,
        processed_urls_file=args.processed_urls_file,
        use_full_content=args.use_full_content,
        limit_per_feed=args.limit_per_feed,
    )