"""
CivicIntel AI Engine - Core Logging Module
"""

import logging
import sys


def configure_logging(level: str = "INFO") -> None:
    """Configure standard stdout logger for the AI service."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

