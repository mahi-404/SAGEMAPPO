"""Feasibility projection / action repair  Pi_F  (paper Sec. XI-E, Eqs. (46)-(52)).

Pipeline (paper order): domain -> power (47) -> bandwidth (48) -> MEC (49) ->
association (50) -> fronthaul overload (Eq. (2)) -> latency / queue repair
(51)-(52) -> predefined local fallback.

Scope
-----
Only *projectable* physical constraints are repaired. The URLLC, tracking,
semantic-fidelity and hallucination-risk constraints (C1-C4) are deliberately left
to the primal-dual learner, as in the paper.

Latency / queue feasibility is evaluated on the NOMINAL latency (mean large-scale
gains; instantaneous fading is not known at decision time), i.e. the "immediately
detectable" violation of the paper. Realised fading can still cause a C5 miss
afterwards; that residual risk is the learner's job.

Closed forms used by the latency repair (M/D/1, Eq. (8))
--------------------------------------------------------
With K = C_{s+1:L}/f_mec and T0 = T1 + K (T1 = every non-queue, non-remote term),
the condition ``T0 + q <= 1/r`` with ``q = r K^2 / (2 (1 - r K))`` is equivalent to
``A r^2 - B r + 1 >= 0`` with ``A = K T0 - K^2/2`` and ``B = K + T0``; the largest
feasible frame rate is its smallest positive root. Conversely, for a given r the
smallest remote time K meeting the deadline is
``K = 2D / ((1 + D r) + sqrt(1 + (D r)^2))`` with ``D = 1/r - T1``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from environment import channel, constraints, latency
from environment.sage_env import ACTION_KEYS, SAGESplitEnv

PROJECTIONS = ("simplex", "proportional")
_TOL = 1e-9  # relative tolerance for nominal C5 / queue checks


# --------------------------------------------------------------------------- #
# Capacity projections
# --------------------------------------------------------------------------- #
def project_capped_simplex(x: np.ndarray, cap: float) -> np.ndarray:
    """Euclidean projection of ``x`` onto {y >= 0, sum(y) <= cap}  (O(n log n)).

    If the non-negative part of ``x`` already fits, it is returned unchanged;
    otherwise ``y = max(x - tau, 0)`` with ``tau > 0`` chosen so that sum(y) = cap.
    """
    v = np.maximum(np.asarray(x, dtype=float), 0.0)
    if cap <= 0.0:
        return np.zeros_like(v)
    if v.sum() <= cap:
        return v
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - cap
    k = np.arange(1, len(u) + 1)
    active = u - css / k > 0
    rho = k[active][-1]
    tau = css[active][-1] / rho
    return np.maximum(v - tau, 0.0)


def project_capped_proportional(x: np.ndarray, cap: float) -> np.ndarray:
    """Rescale the non-negative part of ``x`` so that sum(y) <= cap."""
    v = np.maximum(np.asarray(x, dtype=float), 0.0)
    total = v.sum()
    if cap <= 0.0:
        return np.zeros_like(v)
    return v if total <= cap else v * (cap / total)


def max_feasible_rate(
    t1_s: float, k_s: float, r_cap: float, rho_margin: float
) -> float:
    """Largest frame rate with nominal T <= 1/r and rho <= 1 - rho_margin (closed form).

    ``t1_s``: all latency terms except the remote compute time ``k_s`` and the queue.
    """
    if t1_s < 0.0 or k_s < 0.0:
        raise ValueError(f"latency terms must be non-negative, got t1={t1_s}, k={k_s}")
    t0 = t1_s + k_s
    if t0 == 0.0:
        return float(r_cap)  # zero latency: every frame rate meets the deadline
    a = k_s * t0 - 0.5 * k_s * k_s
    b = k_s + t0
    disc = b * b - 4.0 * a
    r_deadline = 2.0 / (b + np.sqrt(disc)) if disc >= 0.0 else np.inf
    r_rho = (1.0 - rho_margin) / k_s if k_s > 0.0 else np.inf
    return float(min(r_cap, r_deadline, r_rho))


def max_remote_time(t1_s: float, r: float, rho_margin: float) -> Optional[float]:
    """Largest remote compute time K = C_rem/f_mec that still meets T <= 1/r at rate r
    (and rho <= 1 - margin); equivalently, the smallest MEC allocation is C_rem / K.

    Returns ``None`` if even K = 0 misses the deadline (``1/r <= t1``).
    """
    d = 1.0 / r - t1_s
    if d <= 0.0:
        return None
    k_max = 2.0 * d / ((1.0 + d * r) + np.sqrt(1.0 + (d * r) ** 2))
    return float(min(k_max, (1.0 - rho_margin) / r))


# --------------------------------------------------------------------------- #
# Projector
# --------------------------------------------------------------------------- #
class FeasibilityProjector:
    """Feasibility-repair operator Pi_F bound to an environment's parameters."""

    def __init__(
        self,
        env: SAGESplitEnv,
        projection: str = "simplex",
        rho_margin: float = 0.05,
        zero_gen_when_local: bool = True,
        verify: bool = True,
    ) -> None:
        if projection not in PROJECTIONS:
            raise ValueError(f"projection must be one of {PROJECTIONS}")
        if not 0.0 <= rho_margin < 1.0:
            raise ValueError("rho_margin must lie in [0, 1)")
        self.env = env
        self.p = env.p
        self.lim = env.limits
        self.projection = projection
        self.rho_margin = rho_margin
        self.zero_gen_when_local = zero_gen_when_local
        self.verify = verify
        self._proj = (project_capped_simplex if projection == "simplex"
                      else project_capped_proportional)
        self._slack = env.p.eps  # relative slack so capacities are met strictly
        self._check_fallback_exists()

    @classmethod
    def from_config(cls, env: SAGESplitEnv, cfg: Dict[str, Any]) -> "FeasibilityProjector":
        f = cfg["feasibility"]
        return cls(env, projection=str(f["projection"]), rho_margin=float(f["rho_margin"]),
                   zero_gen_when_local=bool(f["zero_gen_when_local"]), verify=bool(f["verify"]))

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def project(
        self, raw_action: Dict[str, np.ndarray], gamma_bar: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
        """Pi_F: raw joint action -> feasible joint action (and a repair report)."""
        a, rep = self._sanitize(raw_action)
        gamma = np.asarray(gamma_bar, dtype=float)
        if gamma.shape != (self.p.n_amm, self.p.n_ap):
            raise ValueError(f"gamma_bar must have shape {(self.p.n_amm, self.p.n_ap)}")
        self._project_power(a, rep)
        self._project_bandwidth(a, rep)
        self._project_mec(a, rep)
        self._project_association(a, gamma, rep)
        self._repair_fronthaul(a, gamma, rep)
        self._repair_latency(a, gamma, rep)
        if self.verify:
            report = self.check(a, gamma)
            if not report["ok"]:
                raise AssertionError(f"projection produced an infeasible action: {report['violations']}")
        return a, rep

    def is_feasible(self, action: Dict[str, np.ndarray], gamma_bar: np.ndarray) -> bool:
        """True iff ``action`` satisfies every projectable constraint (nominal C5/queue)."""
        return bool(self.check(action, gamma_bar)["ok"])

    def check(self, action: Dict[str, np.ndarray], gamma_bar: np.ndarray) -> Dict[str, Any]:
        """Constraint report: ``{"ok": bool, "violations": {name: worst violation}}``."""
        a = self._as_arrays(action)
        gamma = np.asarray(gamma_bar, dtype=float)
        N, L = self.p.n_amm, self.p.n_layers
        s_raw = a["split"]
        if np.any(s_raw != np.rint(s_raw)) or np.any(s_raw < 0) or np.any(s_raw > L):
            return {"ok": False, "violations": {"split_invalid": float(np.max(np.abs(s_raw)))}}
        a["split"] = s = s_raw.astype(int)
        offload = s < L
        d_tx = self.env.profile.tx_bits(s, np.clip(a["c"], 1e-12, 1.0))
        zeros_n = np.zeros(N)
        empty = np.zeros((N, 0))
        v = constraints.compute_constraint_violations(
            self.lim, a, offload=offload, tx_bits=d_tx, b_dl_hz=self._b_dl(),
            latency_s=zeros_n, rho_queue=zeros_n, h_th=zeros_n, h_max=np.ones(N),
            iou=empty, phi=empty, phi_min=empty, risk=empty,
            critical=np.zeros((N, 0), dtype=bool), energy_j=zeros_n, aoi_s=zeros_n,
            aoi_next_s=zeros_n)
        worst = {
            "domain": float(np.max(v["domain"])),
            "radio_power": float(np.max(v["radio_power"])),
            "radio_bw_ul": float(v["radio_bw_ul"]),
            "mec_capacity": float(v["mec_capacity"]),
            "mec_urllc": float(v["mec_urllc"]),
            "association": float(np.max(v["association"])),
            "no_ap_offload": float(np.max(v["no_ap_offload"])),
            "fronthaul": float(np.max(v["fronthaul"])),
        }
        # nominal C5 (T <= 1/r) and queue stability (rho <= 1 - margin). Evaluated on the
        # domain-clipped action: out-of-domain values are already reported as ``domain``
        # violations and would make the nominal latency meaningless.
        ac = self._clip_domain(a)
        ac["split"], ac["ap"] = s, a["ap"]
        c5 = np.zeros(N)
        rho_excess = np.zeros(N)
        for i in range(N):
            t1, k = self._t1_k(ac, i, int(s[i]), ac["f_loc"][i], ac["f_mec"][i],
                               ac["rho_gen"][i], ac["ap"][i], gamma)
            if not np.isfinite(t1):
                c5[i] = np.inf
                continue
            r_feas = max_feasible_rate(t1, k, np.inf, self.rho_margin)
            c5[i] = max(ac["r"][i] / r_feas - 1.0, 0.0)
            if offload[i]:
                rho_excess[i] = max(ac["r"][i] * k - (1.0 - self.rho_margin), 0.0)
        worst["nominal_c5"] = float(np.max(c5))
        worst["queue_rho"] = float(np.max(rho_excess))
        tol = {name: (_TOL if name in ("nominal_c5", "queue_rho") else 1e-12) for name in worst}
        ok = all(worst[name] <= tol[name] for name in worst)
        return {"ok": ok, "violations": worst}

    # ------------------------------------------------------------------ #
    # Steps
    # ------------------------------------------------------------------ #
    def _sanitize(self, raw: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
        """Validate shapes/finiteness and clip to the domain (C12)."""
        a = self._as_arrays(raw)
        rd, cp, L = self.p.radio, self.p.compute, self.p.n_layers
        rep = {k: 0 for k in (
            "domain_clipped", "power_scaled", "bandwidth_projected", "mec_projected",
            "ap_trimmed", "ap_assigned", "fh_removed", "fh_reassigned", "fh_fallback",
            "rate_reduced", "mec_boosted", "gen_off", "split_changed", "fallback_local")}
        before = {k: a[k].copy() for k in ("split", "c", "r", "f_loc", "rho_gen",
                                           "f_mec", "f_mec_gen", "b_comm", "b_sens",
                                           "p_comm", "p_sens")}
        a = self._clip_domain(a)
        changed = np.zeros(self.p.n_amm, dtype=bool)
        for key, old in before.items():
            changed |= a[key] != old
        rep["domain_clipped"] = int(changed.sum())
        return a, rep

    def _clip_domain(self, a: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Clip every variable into its domain C12 (returns a modified copy)."""
        rd, cp, L = self.p.radio, self.p.compute, self.p.n_layers
        a = {k: v.copy() for k, v in a.items()}
        a["split"] = np.clip(np.rint(a["split"]), 0, L).astype(int)
        a["c"] = np.clip(a["c"], rd.c_min, 1.0)
        a["r"] = np.clip(a["r"], rd.r_min, rd.r_max)
        a["f_loc"] = np.clip(a["f_loc"], cp.f_loc_min_hz, cp.f_loc_max_hz)
        a["rho_gen"] = np.clip(a["rho_gen"], 0.0, 1.0)
        for key in ("f_mec", "f_mec_gen", "b_comm", "b_sens", "p_comm", "p_sens"):
            a[key] = np.maximum(a[key], 0.0)
        if self.zero_gen_when_local:
            a["rho_gen"] = np.where(a["split"] == L, 0.0, a["rho_gen"])
        return a

    def _project_power(self, a: Dict[str, np.ndarray], rep: Dict[str, int]) -> None:
        """Eq. (47): p_comm + p_sens <= P_max (joint rescaling keeps their ratio)."""
        cap = self.lim.p_max_w * (1.0 - self._slack)
        total = a["p_comm"] + a["p_sens"]
        scale = np.where(total > cap, cap / np.maximum(total, 1e-300), 1.0)
        rep["power_scaled"] = int(np.sum(scale < 1.0))
        a["p_comm"], a["p_sens"] = a["p_comm"] * scale, a["p_sens"] * scale

    def _project_bandwidth(self, a: Dict[str, np.ndarray], rep: Dict[str, int]) -> None:
        """Eq. (48): sum_i (b_comm + b_sens) <= B_ul_max (downlink is not a decision)."""
        cap = self.lim.b_ul_max_hz * (1.0 - self._slack)
        total = a["b_comm"] + a["b_sens"]
        if total.sum() <= cap:
            return
        new_total = self._proj(total, cap)
        ratio = np.where(total > 0.0, new_total / np.maximum(total, 1e-300), 0.0)
        a["b_comm"], a["b_sens"] = a["b_comm"] * ratio, a["b_sens"] * ratio
        rep["bandwidth_projected"] = 1

    def _project_mec(self, a: Dict[str, np.ndarray], rep: Dict[str, int]) -> None:
        """Eq. (49): sum_i (f_mec + f_gen) <= F_total, and the URLLC reserve
        sum_{i in S_URLLC} f_mec <= F_URLLC."""
        mask = self.lim.urllc_mask
        cap_u = self.lim.f_urllc_flops * (1.0 - self._slack)
        cap_t = self.lim.f_total_flops * (1.0 - self._slack)
        touched = False
        if mask.any() and a["f_mec"][mask].sum() > cap_u:
            a["f_mec"][mask] = self._proj(a["f_mec"][mask], cap_u)
            touched = True
        x = np.concatenate([a["f_mec"], a["f_mec_gen"]])
        if x.sum() > cap_t:
            x = self._proj(x, cap_t)  # only ever decreases entries, so the reserve still holds
            a["f_mec"], a["f_mec_gen"] = x[: self.p.n_amm].copy(), x[self.p.n_amm:].copy()
            touched = True
        rep["mec_projected"] = int(touched)

    def _project_association(
        self, a: Dict[str, np.ndarray], gamma: np.ndarray, rep: Dict[str, int]
    ) -> None:
        """Eq. (50): keep at most M_i^max highest-valued APs (score > 0.5 requested).

        Ties are broken by channel gain. An offloading AMM that requested no AP gets
        its highest-scoring one (a split with s < L needs an AP).
        """
        n, m_cap, L = self.p.n_amm, min(self.lim.max_aps, self.p.n_ap), self.p.n_layers
        out = np.zeros((n, self.p.n_ap))
        for i in range(n):
            scores = a["ap"][i]
            cand = np.flatnonzero(scores > 0.5)
            ranked = cand[np.lexsort((-gamma[i, cand], -scores[cand]))]
            keep = ranked[:m_cap]
            if len(ranked) > m_cap:
                rep["ap_trimmed"] += 1
            if len(keep) == 0 and a["split"][i] < L:
                keep = np.array([np.lexsort((-gamma[i], -scores))[0]])
                rep["ap_assigned"] += 1
            out[i, keep] = 1.0
        a["ap"] = out

    def _repair_fronthaul(
        self, a: Dict[str, np.ndarray], gamma: np.ndarray, rep: Dict[str, int]
    ) -> None:
        """Eq. (2): while an AP is overloaded drop (or reassign) its lowest-priority
        association; priority = channel gain gamma_bar_i^m (weakest link first)."""
        cap = self.lim.fronthaul_bits
        L = self.p.n_layers
        for _ in range(2 * self.p.n_amm * self.p.n_ap + self.p.n_amm + 1):
            d = self._fh_term(a)
            load = (a["ap"] * d[:, None]).sum(axis=0)
            over = np.flatnonzero(load > cap)
            if len(over) == 0:
                return
            m = over[np.argmax(load[over] - cap)]
            users = np.flatnonzero((a["ap"][:, m] > 0.5) & (d > 0.0))
            i = users[np.argmin(gamma[users, m])]
            a["ap"][i, m] = 0.0
            rep["fh_removed"] += 1
            if a["ap"][i].sum() == 0 and a["split"][i] < L:
                load = (a["ap"] * d[:, None]).sum(axis=0)
                options = [k for k in np.argsort(-gamma[i]) if k != m and load[k] + d[i] <= cap]
                if options:
                    a["ap"][i, options[0]] = 1.0
                    rep["fh_reassigned"] += 1
                else:
                    self._fallback_local(a, i)
                    rep["fh_fallback"] += 1
        raise RuntimeError("fronthaul repair did not converge")  # cannot happen; bug detector

    def _repair_latency(
        self, a: Dict[str, np.ndarray], gamma: np.ndarray, rep: Dict[str, int]
    ) -> None:
        """Eqs. (51)-(52): per AMM, in index order, repair nominal T <= 1/r and rho < 1.

        Ladder: frame rate -> MEC boost (spare capacity) -> generative off ->
        next-closest split points -> predefined local fallback.
        """
        L = self.p.n_layers
        for i in range(self.p.n_amm):
            if self._amm_ok(a, i, gamma):
                continue
            s0 = int(a["split"][i])
            order = [s0] + sorted((s for s in range(L) if s != s0), key=lambda s: (abs(s - s0), s))
            for s in order:
                sol = self._attempt(a, i, s, gamma)
                if sol is not None:
                    self._commit(a, i, s, sol, rep)
                    break
            else:
                self._fallback_local(a, i)
                rep["fallback_local"] += 1
                continue

    # ------------------------------------------------------------------ #
    # Latency-repair helpers
    # ------------------------------------------------------------------ #
    def _t1_k(
        self, a: Dict[str, np.ndarray], i: int, s: int, f_loc: float, f_mec: float,
        rho_gen: float, ap_row: np.ndarray, gamma: np.ndarray,
    ) -> Tuple[float, float]:
        """Return (T1, K): nominal latency without queue / remote compute, and K = C_rem/f_mec.

        Uses the canonical latency and rate functions with the mean (large-scale) gain.
        """
        p, env = self.p, self.env
        sv = np.array([s])
        offload = sv < p.n_layers
        g = np.array([float(np.sum(ap_row * gamma[i]))])
        eps = p.eps
        rate_ul = channel.achievable_rate(
            a["b_comm"][i:i + 1], a["p_comm"][i:i + 1], g, env.n0, p.channel.interference_ul_w, eps)
        rate_dl = channel.achievable_rate(
            np.array([p.radio.B_dl_max_hz / p.n_amm]), np.array([p.channel.dl_power_per_amm_w]),
            g, env.n0, p.channel.interference_dl_w, eps)
        lat = latency.compute_latency(
            local_flops=env.profile.local_workload(sv), remote_flops=env.profile.remote_workload(sv),
            tx_bits=env.profile.tx_bits(sv, np.clip(a["c"][i:i + 1], 1e-12, 1.0)), offload=offload,
            f_loc=np.array([f_loc]), f_mec=np.array([f_mec]), f_mec_gen=a["f_mec_gen"][i:i + 1],
            rho_gen=np.array([rho_gen]), rate_ul=rate_ul, rate_dl=rate_dl,
            queue_delay=np.zeros(1), eta_loc=p.compute.eta_loc, c_gen_flops=p.compute.c_gen_flops,
            s_meta_bits=p.compute.s_meta_bits, cap_s=p.compute.latency_cap_s, eps=eps)
        if lat["total"][0] >= p.compute.latency_cap_s:
            return np.inf, 0.0  # numerically capped => certainly infeasible
        k = float(lat["remote"][0])
        return float(lat["total"][0]) - k, k

    def _amm_ok(self, a: Dict[str, np.ndarray], i: int, gamma: np.ndarray) -> bool:
        t1, k = self._t1_k(a, i, int(a["split"][i]), a["f_loc"][i], a["f_mec"][i],
                           a["rho_gen"][i], a["ap"][i], gamma)
        if not np.isfinite(t1):
            return False
        return a["r"][i] <= max_feasible_rate(t1, k, np.inf, self.rho_margin) * (1.0 + _TOL)

    def _spare_mec(self, a: Dict[str, np.ndarray], i: int) -> float:
        total = self.lim.f_total_flops * (1.0 - self._slack) - float(np.sum(a["f_mec"] + a["f_mec_gen"]))
        spare = total
        if self.lim.urllc_mask[i]:
            used = float(np.sum(a["f_mec"][self.lim.urllc_mask]))
            spare = min(spare, self.lim.f_urllc_flops * (1.0 - self._slack) - used)
        return max(spare, 0.0)

    def _dtx(self, a: Dict[str, np.ndarray], i: int, s: int) -> float:
        d = float(self.env.profile.tx_bits(np.array([s]), a["c"][i:i + 1])[0])
        return d * (float(a["r"][i]) if self.lim.fronthaul_per_second else 1.0)

    def _fh_fits(self, a: Dict[str, np.ndarray], i: int, s: int, ap_row: np.ndarray) -> bool:
        """Would AMM i with split ``s`` on ``ap_row`` respect every AP's fronthaul capacity?"""
        d = self._fh_term(a)
        d[i] = self._dtx(a, i, s)
        trial = a["ap"].copy()
        trial[i] = ap_row
        return bool(np.all((trial * d[:, None]).sum(axis=0) <= self.lim.fronthaul_bits))

    def _fh_term(self, a: Dict[str, np.ndarray]) -> np.ndarray:
        d = self.env.profile.tx_bits(a["split"], a["c"])
        return d * (a["r"] if self.lim.fronthaul_per_second else 1.0)

    def _attempt(
        self, a: Dict[str, np.ndarray], i: int, s: int, gamma: np.ndarray
    ) -> Optional[Dict[str, Any]]:
        """Try to make AMM i feasible with split ``s``; None if impossible."""
        L = self.p.n_layers
        r_cur, r_min = float(a["r"][i]), self.lim.r_min
        f_loc, f_mec = float(a["f_loc"][i]), float(a["f_mec"][i])
        if s == L:
            ap_row, rho_options = np.zeros(self.p.n_ap), [0.0]
        else:
            ap_row = a["ap"][i].copy()
            if ap_row.sum() == 0:
                ap_row = self._pick_ap(a, i, s, gamma)
                if ap_row is None:
                    return None
            elif s != int(a["split"][i]) and not self._fh_fits(a, i, s, ap_row):
                return None
            rho0 = float(a["rho_gen"][i])
            rho_options = [rho0, 0.0] if rho0 > 0.0 else [0.0]
        for rho_gen in rho_options:
            for boost in (False, True) if s < L else (False,):
                f = f_mec
                if boost:
                    # T1 does not depend on f_mec; use the full MEC capacity as a reference
                    # so the remote term cannot hit the numerical latency cap
                    t1, _ = self._t1_k(a, i, s, f_loc, self.lim.f_total_flops, rho_gen, ap_row, gamma)
                    if not np.isfinite(t1):
                        continue
                    k_req = max_remote_time(t1, r_min, self.rho_margin)
                    c_rem = float(self.env.profile.remote_workload(np.array([s]))[0])
                    if k_req is None or k_req <= 0.0:
                        continue
                    f_req = c_rem / k_req
                    if f_req <= f_mec:
                        continue  # same as the no-boost attempt
                    spare = self._spare_mec(a, i)
                    if f_req > f_mec + spare:
                        continue
                    f = min(f_req * (1.0 + 1e-9), f_mec + spare)
                t1, k = self._t1_k(a, i, s, f_loc, f, rho_gen, ap_row, gamma)
                if not np.isfinite(t1):
                    continue
                r_feas = max_feasible_rate(t1, k, r_cur, self.rho_margin)
                if r_feas >= r_min * (1.0 - 1e-12):
                    return {"r": max(r_feas, r_min), "f_mec": f, "rho_gen": rho_gen,
                            "ap": ap_row, "boosted": boost, "gen_off": rho_gen < a["rho_gen"][i]}
        return None

    def _pick_ap(
        self, a: Dict[str, np.ndarray], i: int, s: int, gamma: np.ndarray
    ) -> Optional[np.ndarray]:
        for m in np.argsort(-gamma[i]):
            row = np.zeros(self.p.n_ap)
            row[m] = 1.0
            if self._fh_fits(a, i, s, row):
                return row
        return None

    def _commit(
        self, a: Dict[str, np.ndarray], i: int, s: int, sol: Dict[str, Any], rep: Dict[str, int]
    ) -> None:
        if s != int(a["split"][i]):
            rep["split_changed"] += 1
        if sol["r"] < a["r"][i]:
            rep["rate_reduced"] += 1
        if sol["boosted"]:
            rep["mec_boosted"] += 1
        if sol["gen_off"]:
            rep["gen_off"] += 1
        a["split"][i] = s
        a["r"][i] = sol["r"]
        a["f_mec"][i] = sol["f_mec"]
        a["rho_gen"][i] = sol["rho_gen"]
        a["ap"][i] = sol["ap"]

    def _fallback_local(self, a: Dict[str, np.ndarray], i: int) -> None:
        """Predefined feasible local-processing action (paper Sec. XI-E, last step).

        s = L, no APs, no MEC / communication resources, no generative
        reconstruction, f_loc = f_max, frame rate reduced to what the local
        pipeline can sustain. Sensing power/bandwidth are kept.
        """
        L = self.p.n_layers
        a["split"][i] = L
        a["ap"][i] = 0.0
        for key in ("f_mec", "f_mec_gen", "b_comm", "p_comm", "rho_gen"):
            a[key][i] = 0.0
        a["f_loc"][i] = self.lim.f_loc_max_hz
        a["r"][i] = min(float(a["r"][i]), self._local_rate_cap())

    def _local_rate_cap(self) -> float:
        c_all = float(self.env.profile.local_workload(np.array([self.p.n_layers]))[0])
        t_local = c_all / (self.p.compute.eta_loc * self.lim.f_loc_max_hz)
        return 1.0 / t_local

    def _check_fallback_exists(self) -> None:
        if self._local_rate_cap() < self.lim.r_min * (1.0 - 1e-12):
            raise ValueError(
                "the predefined local fallback is infeasible under this configuration: "
                "even at f_loc_max and r_min the local pipeline misses T <= 1/r")

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #
    def _b_dl(self) -> np.ndarray:
        return np.full(self.p.n_amm, self.p.radio.B_dl_max_hz / self.p.n_amm)

    def _as_arrays(self, action: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Copy an action into float arrays after checking keys, shapes and finiteness.

        ``split`` stays float here; callers convert it to int once validated.
        """
        missing = [k for k in ACTION_KEYS if k not in action]
        if missing:
            raise KeyError(f"action is missing keys: {missing}")
        N, M = self.p.n_amm, self.p.n_ap
        out: Dict[str, np.ndarray] = {}
        for key in ACTION_KEYS:
            arr = np.array(action[key], dtype=float)
            expected = (N, M) if key == "ap" else (N,)
            if arr.shape != expected:
                raise ValueError(f"action['{key}'] must have shape {expected}, got {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"non-finite entries in action['{key}']")
            out[key] = arr
        return out
