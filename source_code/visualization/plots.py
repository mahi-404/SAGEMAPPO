"""Plot helpers (matplotlib). Palette: validated categorical slots 1-6 (light surface); markers/linestyles and
direct end labels give the secondary encoding the contrast warning requires."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# method -> (label, colour, marker); fixed per method (colour follows the entity, never the rank)
STYLE = {
    "sage_mappo": ("SAGE-MAPPO (carry queues)", "#2a78d6", "o"),
    "sage_mappo_reset": ("SAGE-MAPPO (reset queues)", "#6250d6", "s"),
    "independent_ppo": ("Independent PPO", "#eb6834", "^"),
    "lyapunov_greedy": ("Lyapunov+Greedy", "#1baf7a", "D"),
    "heuristic": ("Heuristic", "#eda100", "v"),
    "random": ("Random", "#e87ba4", "x"),
}
STYLE_ABL = {
    "A": ("A: full SAGE-MAPPO", "#2a78d6", "o"),
    "B": ("B: no Lyapunov queues", "#6250d6", "s"),
    "C": ("C: no dual multipliers", "#1baf7a", "D"),
    "D": ("D: no projection", "#eda100", "v"),
    "E": ("E: Independent PPO", "#eb6834", "^"),
}
INK, GRID = "#1a1a19", "#e6e5e0"


def _ax(figsize=(6.4, 4.0)):
    fig, ax = plt.subplots(figsize=figsize, dpi=140)
    ax.set_facecolor("#fcfcfb"); fig.patch.set_facecolor("#fcfcfb")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(colors=INK, labelsize=8)
    return fig, ax


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return str(path)


def line_with_ci(x: Sequence[float], series: Dict[str, Dict[str, Sequence[float]]], xlabel: str, ylabel: str,
                 title: str, path, logx: bool = False, hlines: Dict[str, float] | None = None) -> str:
    """series: key -> {"mean": [...], "ci": [...]} (ci half-width, NaN allowed); hlines: key -> constant."""
    fig, ax = _ax()
    for k, d in series.items():
        lab, col, mk = STYLE[k]
        m, c = np.asarray(d["mean"], float), np.asarray(d["ci"], float)
        ax.plot(x, m, color=col, lw=2, marker=mk, ms=5, label=lab)
        if np.isfinite(c).all():
            ax.fill_between(x, m - c, m + c, color=col, alpha=0.15, lw=0)
    for k, v in (hlines or {}).items():
        lab, col, _ = STYLE[k]
        ax.axhline(v, color=col, lw=1.5, ls="--", label=lab)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel, color=INK, fontsize=9); ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    return _save(fig, path)


def grouped_bars(stats: Dict[str, Dict[str, float]], ylabel: str, title: str, path, style=None) -> str:
    """stats: method key -> {"mean", "ci_half", "n"} (one bar per method; error bar only when n>1)."""
    fig, ax = _ax((7.2, 4.0))
    style = style or STYLE
    keys = list(stats)
    for i, k in enumerate(keys):
        lab, col, _ = style[k]
        s = stats[k]
        err = s["ci_half"] if s["n"] > 1 else 0
        ax.bar(i, s["mean"], width=0.6, color=col, yerr=err, capsize=3, ecolor=INK, error_kw={"lw": 1})
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([style[k][0].replace(" (", "\n(").replace(": ", ":\n") for k in keys], fontsize=7, color=INK)
    ax.set_ylabel(ylabel, color=INK, fontsize=9); ax.set_title(title, color=INK, fontsize=10, loc="left")
    return _save(fig, path)
