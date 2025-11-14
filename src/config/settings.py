# src/config/settings.py

from pydantic import BaseSettings


class Settings(BaseSettings):
    # Postgres: e.g. postgresql://user:password@localhost:5432/misinfo_db
    DATABASE_URL: str = "postgresql://user:password@localhost:5432/misinfo_db"

    # Directory where the fine-tuned transformer model is saved
    MODEL_DIR: str = "data/models/arabic_news_transformer"

    APP_NAME: str = "Arabic Misinfo Detector API"

    class Config:
        env_file = ".env"  # optional, if you want to load env vars from a file


settings = Settings()