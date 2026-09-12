from __future__ import annotations

import os
import sys
from pathlib import Path

from loguru import logger

from online_writing.config.config import Config

_LOGGING_CONFIGURED = False


def get_log_file_path() -> Path:
    output_dir = Path(getattr(Config, "output_dir", "") or ".").expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / "system.log"


def configure_logging(force: bool = False) -> Path:
    """Configure the shared Loguru logger for both terminal and file output."""

    global _LOGGING_CONFIGURED
    log_file_path = get_log_file_path()

    if _LOGGING_CONFIGURED and not force:
        return log_file_path

    logger.remove()
    log_format = "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {file.name}:{line} | {message}"
    console_level = os.getenv("LOG_LEVEL", "INFO").upper()
    file_level = os.getenv("FILE_LOG_LEVEL", console_level).upper()
    logger.add(
        sys.stderr,
        level=console_level,
        format=log_format,
        enqueue=True,
        backtrace=False,
        diagnose=False,
    )
    logger.add(
        str(log_file_path),
        level=file_level,
        encoding="utf-8",
        format=log_format,
        enqueue=True,
        rotation="20 MB",
        retention="14 days",
        compression="gz",
        backtrace=False,
        diagnose=False,
    )
    _LOGGING_CONFIGURED = True
    return log_file_path
