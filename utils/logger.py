"""Structured rotating file logger for the trading bot."""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from typing import Final

_LOG_DIR: Final[str] = "logs"
_DEFAULT_FORMAT: Final[str] = (
    "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)


def get_logger(name: str) -> logging.Logger:
    """
    Return a module-level logger writing to rotating ``logs/bot.log``.

    Args:
        name: Logger name (typically ``__name__`` or logical subsystem).

    Returns:
        Configured :class:`logging.Logger` instance.
    """

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    os.makedirs(_LOG_DIR, exist_ok=True)
    path = os.path.join(_LOG_DIR, "bot.log")
    handler = RotatingFileHandler(
        path,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))
    logger.addHandler(handler)

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_DEFAULT_FORMAT))
    logger.addHandler(console)

    logger.propagate = False
    return logger
