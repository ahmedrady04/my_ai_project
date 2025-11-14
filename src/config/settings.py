# src/config/settings.py

from pydantic import BaseSettings


class Settings(BaseSettings):
    # --- Core app ---
    APP_NAME: str = "Arabic Misinfo & Propaganda Detector"

    # --- Database ---
    # Example: postgresql://user:password@localhost:5432/misinfo_db
    DATABASE_URL: str = "postgresql://user:password@localhost:5432/misinfo_db"

    # --- Models ---
    MODEL_DIR: str = "data/models/arabic_news_transformer"
    SPAN_MODEL_DIR: str = "data/models/arabic_span_classifier"
    ENABLE_SPAN_DETECTOR: bool = True

    # --- Ingestion ---
    RSS_CONFIG_PATH: str = "config/rss_feeds.json"

    class Config:
        env_file = ".env"


settings = Settings()