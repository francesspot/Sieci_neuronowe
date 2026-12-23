"""Configure application logging (console and optional file)."""

from __future__ import annotations

import logging
from pathlib import Path

from src.config import ProjectConfig


def setup_logging(config: ProjectConfig) -> logging.Logger:
    """Return the project logger with console and file handlers."""
    log_level = getattr(logging, config.logging.level.upper(), logging.INFO)
    logger = logging.getLogger("defense_tech_investment")
    logger.setLevel(log_level)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setLevel(log_level)
    console.setFormatter(formatter)
    logger.addHandler(console)

    log_file: Path = config.logging.file
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.info("Logowanie skonfigurowane (poziom=%s, plik=%s).", config.logging.level, log_file)
    return logger