"""Checkpoint helpers.

Phase 0 only provides JSON helpers (used for ``dual_variables.json``).
Model/optimizer saving (``actor.pt``, ``critic.pt`` ...) is added in Phase 5,
when the networks exist.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    """Write a dict to JSON, creating parent directories."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def load_json(path: str | Path) -> Dict[str, Any]:
    """Read a JSON file into a dict."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ----------------------------------------------------------------------------
# Phase 5: model / optimiser checkpoints (spec Sec. 24).
# ----------------------------------------------------------------------------
def save_model_checkpoint(directory, actor, critic, opt_actor, opt_critic,
                          extra: Dict[str, Any] | None = None) -> Path:
    """Write actor.pt, critic.pt, optimizer_actor.pt, optimizer_critic.pt (+ meta.json)."""
    import torch

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(actor.state_dict(), out / "actor.pt")
    torch.save(critic.state_dict(), out / "critic.pt")
    torch.save(opt_actor.state_dict(), out / "optimizer_actor.pt")
    torch.save(opt_critic.state_dict(), out / "optimizer_critic.pt")
    save_json(dict(extra or {}), out / "meta.json")
    return out


def load_model_checkpoint(directory, actor, critic, opt_actor=None, opt_critic=None) -> Dict[str, Any]:
    """Restore the files written by :func:`save_model_checkpoint`; returns ``meta.json``."""
    import torch

    src = Path(directory)
    actor.load_state_dict(torch.load(src / "actor.pt", map_location="cpu"))
    critic.load_state_dict(torch.load(src / "critic.pt", map_location="cpu"))
    if opt_actor is not None:
        opt_actor.load_state_dict(torch.load(src / "optimizer_actor.pt", map_location="cpu"))
    if opt_critic is not None:
        opt_critic.load_state_dict(torch.load(src / "optimizer_critic.pt", map_location="cpu"))
    return load_json(src / "meta.json")
