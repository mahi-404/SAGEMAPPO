"""Baseline 3: deterministic rule-based heuristic (spec Phase 9).

No learning, no randomness, no neural network, no search over candidates. Each AMM applies the
rules below to its own local observation (plus last-slot feedback), then the Phase-3 projector makes
the joint action feasible, exactly as for every other method.

Rules (all thresholds in ``heuristic:`` of the config):

  R1 energy pressure       last-slot energy >= energy_hi_frac * budget           -> fully local
  R2 offloading favoured   best gain >= ch_good_db AND MEC load < mec_hi         -> split_offload
     otherwise                                                                    -> split_default
  R3 MEC overloaded        offloading AND MEC load >= mec_hi                     -> mec_shift more local layers
  R4 AP overloaded         pick APs by gain, skipping those with load >= ap_hi   -> next feasible AP
  R5 AoI high              AoI >= aoi_hi_frac * aoi_max                          -> frame rate boosted
                           (not while R1 fires, unless aoi_boost_under_energy_pressure: the energy limit wins)
  R6 fidelity low          a critical object below margin * phi_min last slot    -> reduce compression (raise c)
  R7 risk high             a critical object above risk_hi_frac * Risk_max       -> reduce generative strength

Resources are split in equal shares (bandwidth, MEC compute, power); the rules decide only the
discrete/structural choices and the frame rate, compression, and generative strength.

Information used: the AMM's local observation (gains, AoI, last-slot energy, AP/MEC load
indicators) and, through ``update(info)``, last slot's measured fidelity and hallucination risk of its
objects. It does not use the Lyapunov queues, the model equations or the realised channel.
Compression/generation levels move by a fixed step per slot while the corresponding condition holds
and relax back to their base value afterwards.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from algorithms.feasibility import FeasibilityProjector
from environment.sage_env import CONTINUOUS_ORDER, SAGESplitEnv

RULES = ("R1_energy_pressure", "R2_offload_favoured", "R2_default", "R3_mec_overloaded",
         "R4_ap_skipped", "R5_aoi_high", "R6_fidelity_low", "R7_risk_high")


class RuleBasedHeuristic:
    name = "heuristic"

    def __init__(self, env: SAGESplitEnv, cfg: Dict[str, Any]) -> None:
        h = cfg["heuristic"]
        self.env, self.p = env, env.p
        L = self.p.n_layers
        self.split_local = L if h["split_local"] is None else int(h["split_local"])
        self.split_offload, self.split_default = int(h["split_offload"]), int(h["split_default"])
        for name, s in (("split_local", self.split_local), ("split_offload", self.split_offload),
                        ("split_default", self.split_default)):
            if not 0 <= s <= L:
                raise ValueError(f"heuristic.{name} must lie in [0, {L}]")
        self.mec_shift = int(h["mec_shift"])
        self.ap_count = int(h["ap_count"])
        if self.mec_shift < 0 or not 1 <= self.ap_count <= self.p.radio.max_aps_per_amm:
            raise ValueError("mec_shift must be >= 0 and ap_count in [1, max_aps_per_amm]")
        self.energy_hi = float(h["energy_hi_frac"]) * self.p.mission.p_budget_w * self.p.mission.slot_duration_s
        self.ch_good_db, self.mec_hi, self.ap_hi = float(h["ch_good_db"]), float(h["mec_hi"]), float(h["ap_hi"])
        self.aoi_hi = float(h["aoi_hi_frac"]) * self.p.mission.aoi_max_s
        self.fid_margin = float(h["fidelity_margin"])
        self.risk_hi = float(h["risk_hi_frac"]) * self.p.semantic.risk_max
        self.r_base, self.r_boost = float(h["r_base_frac"]), float(h["r_boost_frac"])
        self.c_base, self.c_step = float(h["c_base"]), float(h["c_step"])
        self.rho_base, self.rho_step = float(h["rho_base"]), float(h["rho_step"])
        for name, v in (("r_base_frac", self.r_base), ("r_boost_frac", self.r_boost),
                        ("rho_base", self.rho_base), ("f_loc_frac", float(h["f_loc_frac"])),
                        ("p_comm_frac", float(h["p_comm_frac"])), ("p_sens_frac", float(h["p_sens_frac"])),
                        ("sens_bw_frac", float(h["sens_bw_frac"])), ("gen_mec_frac", float(h["gen_mec_frac"]))):
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"heuristic.{name} must lie in [0, 1]")
        if not self.p.radio.c_min <= self.c_base <= 1.0 or self.c_step < 0 or self.rho_step < 0:
            raise ValueError("c_base must lie in [c_min, 1]; steps must be >= 0")
        if float(h["p_comm_frac"]) + float(h["p_sens_frac"]) > 1.0:
            raise ValueError("p_comm_frac + p_sens_frac must be <= 1")
        self.boost_under_pressure = bool(h["aoi_boost_under_energy_pressure"])
        self.f_loc_frac = float(h["f_loc_frac"])
        self.bw_mult = float(h["bw_comm_mult"])
        self.pc, self.ps = float(h["p_comm_frac"]), float(h["p_sens_frac"])
        self.sens_bw, self.gen_frac = float(h["sens_bw_frac"]), float(h["gen_mec_frac"])
        self.projector = FeasibilityProjector.from_config(env, cfg)
        M = self.p.n_ap                                  # local-observation layout (see sage_env._build_state)
        self.i_gain = slice(0, M)
        self.i_aoi, self.i_energy = M, M + 3
        self.i_ap_load = slice(M + 7, 2 * M + 7)
        self.i_mec_load = 2 * M + 7
        self.reset(env)

    # ------------------------------------------------------------------ Policy API
    def reset(self, env: SAGESplitEnv) -> None:
        self.env = env
        n = self.p.n_amm
        self.c_level = np.full(n, self.c_base)
        self.rho_level = np.full(n, self.rho_base)
        self.last_rules: List[List[str]] = [[] for _ in range(n)]

    def update(self, info: Dict[str, Any]) -> None:
        """Last-slot feedback for R6 and R7 (critical objects only, as in constraints C3 and C4)."""
        crit = np.asarray(info["critical"], dtype=bool)
        deficit = np.any(crit & (np.asarray(info["phi"]) < self.fid_margin * np.asarray(info["phi_min"])), axis=1)
        risky = np.any(crit & (np.asarray(info["risk"]) > self.risk_hi), axis=1)
        self.c_level = np.where(deficit, np.minimum(1.0, self.c_level + self.c_step),
                                np.maximum(self.c_base, self.c_level - self.c_step))
        self.rho_level = np.where(risky, np.maximum(0.0, self.rho_level - self.rho_step),
                                  np.minimum(self.rho_base, self.rho_level + self.rho_step))

    def act(self, state: Dict[str, np.ndarray], env: SAGESplitEnv, queues: Any = None) -> Dict[str, np.ndarray]:
        raw = self.raw_action(state["local"], env.gamma_bar)
        action, _ = self.projector.project(raw, env.gamma_bar)
        return action

    # ------------------------------------------------------------------ the rules
    def decide(self, i: int, obs: np.ndarray) -> Dict[str, Any]:
        """Apply R1-R7 to AMM ``i``'s observation row; returns its design and the rules that fired."""
        L = self.p.n_layers
        fired: List[str] = []
        gain, load_ap = obs[self.i_gain], obs[self.i_ap_load]
        mec_load = float(obs[self.i_mec_load])
        if float(obs[self.i_energy]) >= self.energy_hi:                           # R1
            split = self.split_local; fired.append("R1_energy_pressure")
        elif float(np.max(gain)) >= self.ch_good_db and mec_load < self.mec_hi:   # R2
            split = self.split_offload; fired.append("R2_offload_favoured")
        else:
            split = self.split_default; fired.append("R2_default")
        if split < L and mec_load >= self.mec_hi:                                 # R3
            split = min(L, split + self.mec_shift); fired.append("R3_mec_overloaded")
        aps: List[int] = []
        if split < L:                                                             # R4
            order = [int(m) for m in np.argsort(-gain)]
            ok = [m for m in order if load_ap[m] < self.ap_hi]
            if len(ok) < len(order):
                fired.append("R4_ap_skipped")
            aps = (ok or order)[: self.ap_count]                                  # all overloaded: best gain
        r_frac = self.r_base
        if float(obs[self.i_aoi]) >= self.aoi_hi and (self.boost_under_pressure or "R1_energy_pressure" not in fired):  # R5
            r_frac = self.r_boost; fired.append("R5_aoi_high")
        if self.c_level[i] > self.c_base + 1e-12:
            fired.append("R6_fidelity_low")
        if self.rho_level[i] < self.rho_base - 1e-12:
            fired.append("R7_risk_high")
        self.last_rules[i] = fired
        return {"split": split, "aps": aps, "r": r_frac, "c": float(self.c_level[i]),
                "rho": 0.0 if split == L else float(self.rho_level[i]), "fired": fired}

    def raw_action(self, local_obs: np.ndarray, gamma: np.ndarray) -> Dict[str, np.ndarray]:
        N, M = self.p.n_amm, self.p.n_ap
        rd = self.p.radio
        fair = 1.0 / N
        split = np.zeros(N, dtype=int)
        ap = np.zeros((N, M))
        u = np.zeros((N, len(CONTINUOUS_ORDER)))
        col = {k: j for j, k in enumerate(CONTINUOUS_ORDER)}
        for i in range(N):
            d = self.decide(i, local_obs[i])
            split[i] = d["split"]
            ap[i, d["aps"]] = 1.0
            u[i, col["c"]] = (d["c"] - rd.c_min) / (1.0 - rd.c_min)
            u[i, col["r"]] = d["r"]
            u[i, col["f_loc"]] = self.f_loc_frac
            u[i, col["f_mec"]] = (1.0 - self.gen_frac) * fair
            u[i, col["f_mec_gen"]] = self.gen_frac * fair
            u[i, col["rho_gen"]] = d["rho"]
            u[i, col["b_comm"]] = self.bw_mult * (1.0 - self.sens_bw) * fair
            u[i, col["b_sens"]] = self.sens_bw * fair
            u[i, col["p_comm"]] = self.pc
            u[i, col["p_sens"]] = self.ps
        return self.env.normalized_to_physical(split, ap, np.clip(u, 0.0, 1.0))
