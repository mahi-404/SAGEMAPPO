"""Structured logging: console logger plus a mandatory CSV metrics writer."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional


def get_logger(
    name: str = "sage_mappo",
    level: str = "INFO",
    log_file: Optional[str | Path] = None,
) -> logging.Logger:
    """Return a configured logger (idempotent for repeated calls)."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        stream = logging.StreamHandler()
        stream.setFormatter(fmt)
        logger.addHandler(stream)
        if log_file is not None:
            path = Path(log_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            fileh = logging.FileHandler(path, encoding="utf-8")
            fileh.setFormatter(fmt)
            logger.addHandler(fileh)
    return logger


class CSVLogger:
    """Append-only CSV writer for per-episode training metrics.

    The column set is fixed by the first row written; later rows must use the
    same keys so that files stay rectangular.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames: Optional[List[str]] = None

    def log(self, row: Dict[str, Any]) -> None:
        """Append one row of metrics."""
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
            with self.path.open("w", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=self._fieldnames).writeheader()
        elif set(row.keys()) != set(self._fieldnames):
            raise ValueError(
                f"CSV columns changed: expected {self._fieldnames}, got {list(row.keys())}"
            )
        with self.path.open("a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=self._fieldnames).writerow(row)
