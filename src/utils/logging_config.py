# src/utils/logging_config.py

import logging
import logging.handlers
from pathlib import Path
from typing import Optional


def configure_logging(
    log_dir: str = "logs",
    log_file: str = "app.log",
    level: int = logging.INFO,
) -> None:
    """
    Configure root logger:
      - Console handler
      - Rotating file handler
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir) / log_file

    logger = logging.getLogger()
    logger.setLevel(level)

    # Clear existing handlers (useful for re-runs)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # Rotating file handler
    fh = logging.handlers.RotatingFileHandler(
        log_path,
        maxBytes=5 * 1024 * 1024,  # 5 MB
        backupCount=5,
        encoding="utf-8",
    )
    fh.setLevel(level)
    fh.setFormatter(formatter)
    logger.addHandler(fh)