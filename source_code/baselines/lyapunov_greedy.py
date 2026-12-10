"""Baseline 1: Lyapunov + Greedy resource allocation (spec Phase 7). Non-learning.

Every slot the controller
  1. observes the state (Q(t), nominal channel gains, the current scene),
  2. enumerates a discretised candidate set,
  3. makes every candidate feasible with the Phase-3 projector and checks feasibility
     (physical constraints by construction, safety constraints C1-C4 nominally),
  4. scores each feasible candidate with the Lyapunov drift-plus-penalty objective (Eq. (23)),
  5. keeps the best candidate.

No neural network, no PPO, no learning. Search structure: a full joint grid is exponential, so the
candidate set is searched by *coordinate ascent*: for each AMM in turn, each decision dimension
(``greedy.stages``) is varied over its discrete levels with all other dimensions held fixed, and the
best candidate so far is kept. All candidates are scored on the JOINT system (shared bandwidth,
MEC, power and fronthaul are therefore accounted for).

Modelling choices (flagged in the README):
* Candidates are scored with the environment's equations under *expected* conditions
  (:meth:`SAGESplitEnv.evaluate_nominal`: mean channel gain, noiseless velocity estimate). The
  controller therefore knows the model and sees the current scene, but not the realised fading or
  sensing noise. It has more information than the learned policies, which is conservative for
  comparisons against SAGE-MAPPO.
* Safety (C1-C4): a candidate is *feasible* if its nominal safety excess
  ``sum_k max(0, G_k - tol_k)`` is within ``safety_slack``. Feasible candidates always beat infeasible
  ones; among feasible ones the larger Lyapunov reward wins; if none is feasible the smaller excess wins.
* Eq. (23)'s AoI term uses the AoI of the *current* slot, so one slot's action cannot change it.
  With ``greedy.aoi_term: next`` the greedy objective uses the predicted next-slot AoI instead,
  otherwise the AoI queue would have no influence on a myopic controller.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from algorithms.feasibility import FeasibilityProjector
from algorithms.lyapunov import VirtualQueues, lyapunov_reward, reward_kwargs
from algorithms.primal_dual import CONSTRAINT_KEYS, constraint_costs, url_mode_from_config
from environment.sage_env import CONTINUOUS_ORDER, SAGESplitEnv

STAGES = ("split_ap", "c", "r", "f_loc", "rho_gen", "bw", "mec", "p_comm", "p_sens")


@dataclass(frozen=True)
class Design:
    """Discrete decision of one AMM (the grid point that is later turned into a raw action)."""
    split: int
    ap_mode: int       # number of APs used (best-gain APs first)
    c: float
    r: float           # fraction of [r_min, r_max]
    f_loc: float       # fraction of [f_min, f_max]
    rho: float
    bw: float          # multiple of the equal share of communication bandwidth
    mec: float         # multiple of the equal share of MEC compute
    pc: float          # communication power, fraction of P_max
    ps: float          # sensing power, fraction of P_max


@dataclass(frozen=True)
class Score:
    excess: float      # nominal safety excess sum_k max(0, G_k - tol_k)
    reward: float      # Lyapunov drift-plus-penalty reward

    def better_than(self, other: "Score", slack: float) -> bool:
        a_ok, b_ok = self.excess <= slack, other.excess <= slack
        if a_ok and b_ok:                                   # both feasible: Lyapunov reward decides
            return self.reward > other.reward
        # otherwise the smaller excess wins; a feasible candidate (excess <= slack) always has a
        # smaller excess than an infeasible one (excess > slack), so feasibility comes first
        if abs(self.excess - other.excess) > 1e-12:
            return self.excess < other.excess
        return self.reward > other.reward


class LyapunovGreedy:
    name = "lyapunov_greedy"

    def __init__(self, env: SAGESplitEnv, cfg: Dict[str, Any]) -> None:
        g = cfg["greedy"]
        self.env, self.p = env, env.p
        self.stages = tuple(g["stages"])
        if any(s not in STAGES for s in self.stages):
            raise ValueError(f"stages must be a subset of {STAGES}")
        self.levels = {k: [float(x) for x in g[f"{k}_levels"]] for k in
                       ("c", "r", "f_loc", "rho_gen", "bw", "mec", "p_comm", "p_sens")}
        if any(len(v) == 0 for v in self.levels.values()):
            raise ValueError("every level list must be non-empty")
        self.passes = int(g["passes"])
        if self.passes < 1:
            raise ValueError("passes must be >= 1")
        self.sens_bw = float(g["sens_bw_frac"])
        self.gen_frac = float(g["gen_mec_frac"])
        if g["aoi_term"] not in ("next", "current"):
            raise ValueError("greedy.aoi_term must be 'next' or 'current'")
        self.aoi_term = str(g["aoi_term"])
        self.slack = float(g["safety_slack"])
        self.tol = {k: float(cfg["primal_dual"]["tolerance"][k]) for k in CONSTRAINT_KEYS}
        self.reward_kw = reward_kwargs(cfg)
        self.url_mode = url_mode_from_config(cfg)
        f = cfg["feasibility"]
        mk = lambda verify: FeasibilityProjector(
            env, projection=str(f["projection"]), rho_margin=float(f["rho_margin"]),
            zero_gen_when_local=bool(f["zero_gen_when_local"]), verify=verify)
        self.scorer_proj = mk(False)       # many candidate evaluations: skip the redundant re-check
        self.final_proj = mk(True)         # the executed action is fully verified
        self.last_diag: Dict[str, Any] = {}

    # ------------------------------------------------------------------ Policy API
    def reset(self, env: SAGESplitEnv) -> None:
        self.env = env

    def act(self, state: Dict[str, np.ndarray], env: SAGESplitEnv,
            queues: VirtualQueues) -> Dict[str, np.ndarray]:
        action, self.last_diag = self.decide(queues.q_energy, queues.q_aoi)
        return action

    # ------------------------------------------------------------------ candidate construction
    def default_design(self) -> Design:
        mid = lambda k: self.levels[k][len(self.levels[k]) // 2]
        return Design(split=self.p.n_layers, ap_mode=1, c=mid("c"), r=mid("r"),
                      f_loc=self.levels["f_loc"][-1], rho=self.levels["rho_gen"][0],
                      bw=mid("bw"), mec=mid("mec"), pc=mid("p_comm"), ps=self.levels["p_sens"][0])

    def stage_candidates(self, d: Design, stage: str) -> List[Design]:
        L, m_max = self.p.n_layers, self.p.radio.max_aps_per_amm
        lv = self.levels
        if stage == "split_ap":
            out = [replace(d, split=L, ap_mode=1)]
            out += [replace(d, split=s, ap_mode=k) for s in range(L) for k in sorted({1, m_max})]
            return out
        field = {"c": "c", "r": "r", "f_loc": "f_loc", "rho_gen": "rho", "bw": "bw", "mec": "mec",
                 "p_comm": "pc", "p_sens": "ps"}[stage]
        return [replace(d, **{field: v}) for v in lv[stage]]

    def build_raw(self, designs: List[Design], gamma: np.ndarray) -> Dict[str, np.ndarray]:
        N, M, L = self.p.n_amm, self.p.n_ap, self.p.n_layers
        rd = self.p.radio
        fair = 1.0 / N
        split = np.array([d.split for d in designs], dtype=int)
        ap = np.zeros((N, M))
        u = np.zeros((N, len(CONTINUOUS_ORDER)))
        col = {k: j for j, k in enumerate(CONTINUOUS_ORDER)}
        for i, d in enumerate(designs):
            if d.split < L:
                ap[i, np.argsort(-gamma[i])[: d.ap_mode]] = 1.0
            u[i, col["c"]] = (d.c - rd.c_min) / (1.0 - rd.c_min)
            u[i, col["r"]] = d.r
            u[i, col["f_loc"]] = d.f_loc
            u[i, col["f_mec"]] = (1.0 - self.gen_frac) * d.mec * fair
            u[i, col["f_mec_gen"]] = self.gen_frac * d.mec * fair
            u[i, col["rho_gen"]] = d.rho
            u[i, col["b_comm"]] = d.bw * (1.0 - self.sens_bw) * fair
            u[i, col["b_sens"]] = self.sens_bw * fair
            u[i, col["p_comm"]] = d.pc
            u[i, col["p_sens"]] = d.ps
        return self.env.normalized_to_physical(split, ap, np.clip(u, 0.0, 1.0))

    # ------------------------------------------------------------------ scoring
    def score(self, designs: List[Design], gamma: np.ndarray, q_e: np.ndarray, q_a: np.ndarray,
              focus: Optional[int] = None) -> Optional[Tuple[Score, Dict[str, np.ndarray]]]:
        """Feasibility + Lyapunov objective of one joint candidate (None if the projector had to
        change the focused AMM's split, i.e. the candidate is not realisable as designed)."""
        raw = self.build_raw(designs, gamma)
        action, _ = self.scorer_proj.project(raw, gamma)
        if focus is not None and action["split"][focus] != designs[focus].split:
            return None
        info = self.env.evaluate_nominal(action)
        aoi = info["aoi_next"] if self.aoi_term == "next" else info["aoi"]
        r_l, _ = lyapunov_reward(utility=info["utility"], energy_j=info["energy"], q_energy=q_e,
                                 q_aoi=q_a, aoi_s=aoi, **self.reward_kw)
        costs = constraint_costs(info, self.url_mode)
        excess = float(sum(max(0.0, costs[k] - self.tol[k]) for k in CONSTRAINT_KEYS))
        return Score(excess, float(r_l)), action

    # ------------------------------------------------------------------ the greedy search
    def decide(self, q_energy: np.ndarray, q_aoi: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        gamma = self.env.gamma_bar
        designs = [self.default_design() for _ in range(self.p.n_amm)]
        best, best_action = self.score(designs, gamma, q_energy, q_aoi)
        initial, n_eval = best, 1
        for _ in range(self.passes):
            for i in range(self.p.n_amm):
                for stage in self.stages:
                    for cand in self.stage_candidates(designs[i], stage):
                        if cand == designs[i]:
                            continue
                        trial = designs[:i] + [cand] + designs[i + 1:]
                        res = self.score(trial, gamma, q_energy, q_aoi, focus=i)
                        n_eval += 1
                        if res is not None and res[0].better_than(best, self.slack):
                            best, best_action, designs = res[0], res[1], trial
        action, _ = self.final_proj.project(best_action, gamma)
        return action, {"score": best, "initial_score": initial, "n_eval": n_eval, "designs": designs}
