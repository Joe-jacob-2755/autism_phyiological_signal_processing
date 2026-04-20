"""structlog JSON logging setup."""
from __future__ import annotations

import logging


def setup_logging(level: str = "INFO", json: bool = True) -> None:
    raise NotImplementedError("TODO: wire structlog processor chain with JSON renderer")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
