"""Configuration loading and identification."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.yaml"


def load_config(
    path: Optional[str | Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load a YAML config and apply nested overrides.

    Args:
        path: Path to a YAML file. Defaults to ``config/config.yaml``.
        overrides: Nested dict merged on top of the file contents,
            e.g. ``{"system": {"N_AMM": 5}}``.

    Returns:
        The configuration dictionary with ``experiment.config_id`` filled in.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file {cfg_path} must contain a YAML mapping")

    if overrides:
        cfg = _deep_merge(cfg, overrides)

    cfg.setdefault("experiment", {})["config_id"] = config_id(cfg)
    return cfg


def config_id(cfg: Dict[str, Any], length: int = 10) -> str:
    """Return a stable short hash identifying a configuration.

    The ``experiment.config_id`` field itself is excluded from the hash.
    """
    clean = copy.deepcopy(cfg)
    clean.get("experiment", {}).pop("config_id", None)
    payload = json.dumps(clean, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    """Write a configuration to YAML (used when saving results/checkpoints)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)


def _deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged
