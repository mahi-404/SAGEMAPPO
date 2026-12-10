"""SAGE-Split mathematical environment (Phase 1, no RL).

API::

    env = SAGESplitEnv.from_config(cfg)
    state = env.reset(seed=42)
    next_state, reward, terminated, truncated, info = env.step(action)

``state`` is a dict with ``"global"`` (critic input, shape ``(G,)``) and
``"local"`` (per-AMM actor inputs, shape ``(N, obs_dim)``).

Action: dict of arrays in PHYSICAL units (see ``ACTION_KEYS``). The environment
does NOT repair actions (that is the Phase-3 feasibility projector); it reports
every violation separately in ``info["violations"]``.

The Phase-1 reward is the diagnostic ``sum_i (U_i - omega_E * E_i)``. The
Lyapunov / primal-dual reward is added in Phase 2. The virtual queues Q^E, Q^Delta
are part of the state but are updated outside the environment
(``set_virtual_queues``) once Phase 2 provides the update rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from environment import aoi as aoi_mod
from environment import channel, constraints, dynamics, energy, latency, sensing, utility
from environment.constraints import Limits
from environment.latency import DNNProfile

ACTION_KEYS: Tuple[str, ...] = (
    "split",       # (N,)   int in {0..L}; 0 = raw offload, L = fully local
    "ap",          # (N, M) AP-association indicator a_i^m
    "c",           # (N,)   compression ratio
    "r",           # (N,)   camera rate (frames/s)
    "f_loc",       # (N,)   local CPU clock (cycles/s)
    "f_mec",       # (N,)   MEC compute for remaining layers (FLOPs/s)
    "f_mec_gen",   # (N,)   MEC compute for generative reconstruction (FLOPs/s)
    "rho_gen",     # (N,)   generative reconstruction strength
    "b_comm",      # (N,)   communication bandwidth (Hz)
    "b_sens",      # (N,)   sensing bandwidth (Hz)
    "p_comm",      # (N,)   communication power (W)
    "p_sens",      # (N,)   sensing power (W)
)

# Column order of the normalised continuous action u in [0, 1]^(N x 10).
CONTINUOUS_ORDER: Tuple[str, ...] = (
    "c", "r", "f_loc", "f_mec", "f_mec_gen", "rho_gen", "b_comm", "b_sens", "p_comm", "p_sens",
)


# --------------------------------------------------------------------------- #
# Parameters (all values come from config/config.yaml; keys must match fields)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChannelParams:
    area_size_m: float
    amm_speed_mps: float
    ref_gain_db: float
    path_loss_exponent: float
    min_distance_m: float
    shadowing_std_db: float
    shadowing_corr: float
    noise_psd_dbm_hz: float
    noise_figure_db: float
    interference_ul_w: float
    interference_dl_w: float
    dl_power_per_amm_w: float


@dataclass(frozen=True)
class RadioParams:
    P_max_w: float
    B_ul_max_hz: float
    B_dl_max_hz: float
    fronthaul_capacity_bits: float
    fronthaul_per_second: bool
    max_aps_per_amm: int
    c_min: float
    r_min: float
    r_max: float


@dataclass(frozen=True)
class ComputeParams:
    F_total_flops: float
    F_urllc_flops: float
    urllc_amm_count: int
    f_loc_min_hz: float
    f_loc_max_hz: float
    eta_loc: float
    kappa_chip: float
    p_idle_w: float
    c_gen_flops: float
    s_meta_bits: float
    latency_cap_s: float
    w_flops: list
    d_bits: list


@dataclass(frozen=True)
class SemanticParams:
    beta1: float
    beta2: float
    xi: list
    eta_gen: float
    risk_max: float
    delta_th: float
    kappa_margin: float
    sensing_gamma0: float
    n_objects: int
    v_rel_range: list
    size_range: list
    classes: list


@dataclass(frozen=True)
class MissionParams:
    slot_duration_s: float
    tau_max_s: float
    eps_urllc: float
    p_budget_w: float
    aoi_max_s: float
    initial_aoi_s: float
    energy_weight: float
    sensing_energy_always: bool
    h_th_cap: float
    url_norm_cap: float


@dataclass(frozen=True)
class EnvParams:
    """All environment parameters (a validated view of the YAML config)."""

    n_amm: int
    n_ap: int
    n_layers: int
    steps_per_episode: int
    eps: float
    seed: int
    channel: ChannelParams
    radio: RadioParams
    compute: ComputeParams
    semantic: SemanticParams
    mission: MissionParams

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "EnvParams":
        env = cfg["env"]
        params = cls(
            n_amm=int(cfg["system"]["N_AMM"]),
            n_ap=int(cfg["system"]["M_AP"]),
            n_layers=int(cfg["system"]["DNN_LAYERS"]),
            steps_per_episode=int(cfg["training"]["STEPS_PER_EPISODE"]),
            eps=float(cfg["numerics"]["eps"]),
            seed=int(cfg["experiment"]["seed"]),
            channel=ChannelParams(**env["channel"]),
            radio=RadioParams(**env["radio"]),
            compute=ComputeParams(**env["compute"]),
            semantic=SemanticParams(**env["semantic"]),
            mission=MissionParams(**env["mission"]),
        )
        params.validate()
        return params

    def validate(self) -> None:
        L = self.n_layers
        if self.n_amm < 1 or self.n_ap < 1 or L < 1:
            raise ValueError("N_AMM, M_AP and DNN_LAYERS must be >= 1")
        if len(self.compute.w_flops) != L:
            raise ValueError(f"env.compute.w_flops needs {L} entries (DNN_LAYERS)")
        if len(self.compute.d_bits) != L + 1:
            raise ValueError(f"env.compute.d_bits needs {L + 1} entries (D(0..L))")
        xi = self.semantic.xi
        if len(xi) != L + 1 or xi[0] != 1.0 or xi[-1] != 1.0:
            raise ValueError("env.semantic.xi needs L+1 entries with xi(0) = xi(L) = 1")
        if not 0.0 < self.mission.eps_urllc < 1.0:
            raise ValueError("eps_urllc must lie in (0, 1)")
        if not 0 <= self.compute.urllc_amm_count <= self.n_amm:
            raise ValueError("urllc_amm_count must lie in [0, N_AMM]")
        if self.radio.c_min <= 0 or self.radio.c_min >= 1:
            raise ValueError("c_min must lie in (0, 1)")


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
class SAGESplitEnv:
    """Slotted SAGE-Split simulation of N AMMs, M APs and one MEC."""

    def __init__(self, params: EnvParams) -> None:
        self.p = params
        p = params
        self.profile = DNNProfile(np.array(p.compute.w_flops), np.array(p.compute.d_bits))
        self.classes = dynamics.ObjectClasses.from_config(p.semantic.classes)
        self.n0 = channel.noise_power_density(
            p.channel.noise_psd_dbm_hz, p.channel.noise_figure_db
        )
        self.ap_pos = dynamics.ap_positions(p.n_ap, p.channel.area_size_m)
        self.xi_table = np.array(p.semantic.xi, dtype=float)
        self.limits = Limits(
            n_amm=p.n_amm, n_ap=p.n_ap, n_layers=p.n_layers,
            p_max_w=p.radio.P_max_w, b_ul_max_hz=p.radio.B_ul_max_hz,
            b_dl_max_hz=p.radio.B_dl_max_hz, f_total_flops=p.compute.F_total_flops,
            f_urllc_flops=p.compute.F_urllc_flops,
            urllc_mask=np.arange(p.n_amm) < p.compute.urllc_amm_count,
            max_aps=p.radio.max_aps_per_amm, fronthaul_bits=p.radio.fronthaul_capacity_bits,
            fronthaul_per_second=p.radio.fronthaul_per_second,
            c_min=p.radio.c_min, r_min=p.radio.r_min, r_max=p.radio.r_max,
            f_loc_min_hz=p.compute.f_loc_min_hz, f_loc_max_hz=p.compute.f_loc_max_hz,
            tau_max_s=p.mission.tau_max_s, delta_th=p.semantic.delta_th,
            risk_max=p.semantic.risk_max, p_budget_w=p.mission.p_budget_w,
            aoi_max_s=p.mission.aoi_max_s, slot_s=p.mission.slot_duration_s,
            queue_margin=p.eps, url_norm_cap=p.mission.url_norm_cap,
        )
        self.obs_dim = 2 * p.n_ap + 11
        self.global_layout = self._global_layout()
        self.global_dim = int(sum(size for _, size in self.global_layout))
        self.rng: np.random.Generator = np.random.default_rng(p.seed)
        self._act_rng: np.random.Generator = np.random.default_rng(p.seed + 1)
        self._t = 0
        self._started = False

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "SAGESplitEnv":
        return cls(EnvParams.from_config(cfg))

    # ------------------------------------------------------------------ #
    # Episode control
    # ------------------------------------------------------------------ #
    def reset(self, seed: Optional[int] = None) -> Dict[str, np.ndarray]:
        """Start a new episode and return the initial state."""
        p = self.p
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self._act_rng = np.random.default_rng(seed + 1)
        N, M = p.n_amm, p.n_ap
        self._t = 0
        self._started = True
        self.amm_pos = dynamics.init_amm_positions(self.rng, N, p.channel.area_size_m)
        self.shadow_db = self.rng.standard_normal((N, M)) * p.channel.shadowing_std_db
        self._update_gamma_bar()
        self.aoi = np.full(N, p.mission.initial_aoi_s)
        self.q_energy = np.zeros(N)
        self.q_aoi = np.zeros(N)
        self._objects = self._draw_objects()
        nominal_sigma = sensing.sensing_variance(
            np.full(N, p.radio.P_max_w / 2.0),
            np.full(N, p.radio.B_ul_max_hz / (4.0 * N)),
            p.semantic.sensing_gamma0, p.eps,
        )
        self._prev = {
            "energy": np.zeros(N), "latency": np.zeros(N), "v_hat": np.zeros(N),
            "sigma_v": np.sqrt(nominal_sigma), "queue_delay": np.zeros(N),
            "f_mec": np.zeros(N), "ap_load": np.zeros(M), "mec_load": 0.0,
            "b_avail": np.array([p.radio.B_ul_max_hz, p.radio.B_dl_max_hz]),
            "p_rem": np.full(N, p.radio.P_max_w),
        }
        return self._build_state()

    def observe(self) -> Dict[str, np.ndarray]:
        """Rebuild the current state from the live internals (e.g. after ``set_virtual_queues``)."""
        if not self._started:
            raise RuntimeError("call reset() before observe()")
        return self._build_state()

    @property
    def gamma_bar(self) -> np.ndarray:
        """Current large-scale gains gamma_bar_i^m, shape ``(N, M)`` (a copy).

        These are the known quantities the feasibility projector (Phase 3) uses
        to evaluate nominal latency; instantaneous fading is never exposed.
        """
        return self._gamma_bar.copy()

    def set_virtual_queues(self, q_energy: np.ndarray, q_aoi: np.ndarray) -> None:
        """Hook for Phase 2: inject the Lyapunov virtual queues into the state."""
        self.q_energy = np.asarray(q_energy, dtype=float).copy()
        self.q_aoi = np.asarray(q_aoi, dtype=float).copy()

    # ------------------------------------------------------------------ #
    # One scheduling slot
    def _evaluate(self, act: Dict[str, np.ndarray], stochastic: bool
                  ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Physics of one slot for a validated action: ``(info, ctx)``.

        ``stochastic=True`` samples Rayleigh fading and the sensing noise from ``self.rng``
        (used by :meth:`step`, draw order unchanged). ``stochastic=False`` is the nominal
        (expected-channel, noiseless-sensing) evaluation: it draws no random numbers and
        does not modify the environment.
        """
        p, N, M, L = self.p, self.p.n_amm, self.p.n_ap, self.p.n_layers
        eps = p.eps
        s = act["split"]
        offload = s < L
        phys, clipped = self._physical_view(act)
        obj, cls = self._objects, self.classes

        # ---- channel (Eq. (1)) ------------------------------------------
        fast = (channel.sample_fading_power(self.rng, self._gamma_bar) if stochastic
                else self._gamma_bar.copy())      # nominal: mean fading gain
        g_real = channel.aggregate_gain(phys["a"], fast)
        g_nom = channel.aggregate_gain(phys["a"], self._gamma_bar)
        b_dl = np.full(N, p.radio.B_dl_max_hz / N)
        p_dl = np.full(N, p.channel.dl_power_per_amm_w)
        rate_ul = channel.achievable_rate(
            phys["b_comm"], phys["p_comm"], g_real, self.n0, p.channel.interference_ul_w, eps)
        rate_dl = channel.achievable_rate(
            b_dl, p_dl, g_real, self.n0, p.channel.interference_dl_w, eps)
        rate_dl_nom = channel.achievable_rate(
            b_dl, p_dl, g_nom, self.n0, p.channel.interference_dl_w, eps)

        # ---- ISAC sensing (Eqs. (3)-(4)) --------------------------------
        var_v = sensing.sensing_variance(
            phys["p_sens"], phys["b_sens"], p.semantic.sensing_gamma0, eps)
        sigma_v = np.sqrt(var_v)
        v_hat = (sensing.sample_velocity_estimate(self.rng, obj.v_rel, sigma_v) if stochastic
                 else np.array(obj.v_rel, dtype=float))   # nominal: E[v_hat] = v_rel

        # ---- split workload, queue and latency (Eqs. (5)-(8)) -----------
        c_loc = self.profile.local_workload(s)
        c_rem = self.profile.remote_workload(s)
        d_tx = self.profile.tx_bits(s, phys["c"])
        rho_q = latency.mec_utilization(phys["r"], c_rem, phys["f_mec"], offload, eps)
        q_delay = latency.mec_queue_delay(
            rho_q, c_rem, phys["f_mec"], offload, p.compute.latency_cap_s, eps)
        lat_kwargs = dict(
            local_flops=c_loc, remote_flops=c_rem, tx_bits=d_tx, offload=offload,
            f_loc=phys["f_loc"], f_mec=phys["f_mec"], f_mec_gen=phys["f_mec_gen"],
            rho_gen=phys["rho_gen"], queue_delay=q_delay, eta_loc=p.compute.eta_loc,
            c_gen_flops=p.compute.c_gen_flops, s_meta_bits=p.compute.s_meta_bits,
            cap_s=p.compute.latency_cap_s, eps=eps,
        )
        lat = latency.compute_latency(rate_ul=rate_ul, rate_dl=rate_dl, **lat_kwargs)
        # latency excluding uplink transmission, nominal downlink: used by the
        # deterministic-equivalent URLLC threshold (Eq. (16)).
        t_other = latency.compute_latency(
            rate_ul=np.full(N, np.inf), rate_dl=rate_dl_nom, **lat_kwargs)["total"]
        T = lat["total"]

        # ---- energy (Eq. (9)) -------------------------------------------
        en = energy.compute_energy(
            local_flops=c_loc, offload=offload, f_loc=phys["f_loc"], r=phys["r"],
            p_comm=phys["p_comm"], p_sens=phys["p_sens"], uplink_time_s=lat["uplink"],
            eta_loc=p.compute.eta_loc, kappa_chip=p.compute.kappa_chip,
            p_idle_w=p.compute.p_idle_w, slot_s=p.mission.slot_duration_s,
            sensing_energy_always=p.mission.sensing_energy_always,
        )
        E = en["total"]

        # ---- semantic utility (Eqs. (10)-(14)) --------------------------
        phi_base = obj.take(cls.phi_base)
        zeta = obj.take(cls.zeta)
        critical = obj.take(cls.critical)
        phi_split = utility.fidelity_split(
            s, phys["c"], phi_base, p.semantic.beta1, p.semantic.beta2, self.xi_table)
        phi = utility.fidelity_generative(phi_split, phys["rho_gen"], phys["c"], p.semantic.eta_gen)
        risk = utility.hallucination_risk(phys["rho_gen"], phys["c"], zeta)
        iou = utility.tracking_iou(
            v_hat, sigma_v, phys["r"], T, obj.width, obj.height, p.semantic.kappa_margin, eps)
        U = utility.mission_utility(obj.take(cls.weight), phi, iou, obj.take(cls.alpha), self.aoi)

        # ---- delivery and AoI (Eq. (15)) --------------------------------
        success = (T <= p.mission.tau_max_s).astype(float)
        aoi_next = aoi_mod.update_aoi(self.aoi, T, success, p.mission.slot_duration_s)

        # ---- URLLC deterministic equivalent (Eqs. (16), (24)) ------------
        gamma_agg = g_nom
        h_max = channel.urllc_gain_limit(gamma_agg, p.mission.eps_urllc)
        h_th = constraints.urllc_threshold_gain(
            offload=offload, t_other_s=t_other, tx_bits=d_tx, b_comm=phys["b_comm"],
            p_comm=phys["p_comm"], tau_max_s=p.mission.tau_max_s, n0=self.n0,
            interference_w=p.channel.interference_ul_w, eps=eps, cap=p.mission.h_th_cap)

        viol = constraints.compute_constraint_violations(
            self.limits, act, offload=offload, tx_bits=d_tx, b_dl_hz=b_dl, latency_s=T,
            rho_queue=rho_q, h_th=h_th, h_max=h_max, iou=iou, phi=phi,
            phi_min=obj.take(cls.phi_min), risk=risk, critical=critical, energy_j=E,
            aoi_s=self.aoi, aoi_next_s=aoi_next)

        reward = float(np.sum(U - p.mission.energy_weight * E))

        # ---- utilisation, flags, finiteness check -----------------------
        f_sum = float(np.sum(phys["f_mec"] + phys["f_mec_gen"]))
        b_ul_sum = float(np.sum(phys["b_comm"] + phys["b_sens"]))
        utilization = {
            "mec": f_sum / p.compute.F_total_flops,
            "bandwidth_ul": b_ul_sum / p.radio.B_ul_max_hz,
            "ap": viol["fronthaul_load"] / p.radio.fronthaul_capacity_bits,
            "aps_per_amm": phys["a"].sum(axis=1),
        }
        flags = {
            "rate_floor_engaged": int(np.sum(offload & (rate_ul <= eps))),
            "mec_floor_engaged": int(np.sum(offload & (phys["f_mec"] <= eps))),
            "sensing_floor_engaged": int(np.sum(phys["p_sens"] * phys["b_sens"] <= eps)),
            "latency_capped": int(np.sum(T >= p.compute.latency_cap_s)),
            "queue_unstable": int(np.sum(offload & (rho_q >= 1.0))),
            "domain_clipped_amms": int(clipped.sum()),
        }
        self._assert_finite(
            T=T, E=E, U=U, aoi_next=aoi_next, rate_ul=rate_ul, rate_dl=rate_dl,
            iou=iou, phi=phi, risk=risk, h_th=h_th, h_max=h_max, reward=np.array(reward))

        info: Dict[str, Any] = {
            "t": self._t,
            "action": {k: np.array(v) for k, v in act.items()},
            "utility": U, "energy": E, "energy_components": en,
            "latency": T, "latency_components": lat,
            "rate_ul": rate_ul, "rate_dl": rate_dl,
            "aoi": self.aoi.copy(), "aoi_next": aoi_next, "delivery_success": success,
            "phi": phi, "iou": iou, "risk": risk, "v_hat": v_hat, "sigma_v": sigma_v,
            "critical": critical, "phi_min": obj.take(cls.phi_min),
            "rho_queue": rho_q, "queue_delay": q_delay, "tx_bits": d_tx,
            "h_th": h_th, "h_max": h_max, "gamma_bar_agg": gamma_agg,
            "violations": viol, "G": viol["aggregates"], "physical_ok": viol["physical_ok"],
            "utilization": utilization, "numerical_flags": flags,
            "diagnostic_reward": reward,
        }
        ctx = {"aoi_next": aoi_next, "phys": phys, "E": E, "T": T, "v_hat": v_hat,
               "sigma_v": sigma_v, "q_delay": q_delay, "viol": viol, "b_dl": b_dl, "f_sum": f_sum}
        return info, ctx

    def evaluate_nominal(self, action: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Side-effect-free expected-channel evaluation of ``action`` in the current slot.

        Uses the mean (large-scale) gains instead of a fading draw and E[v_hat] = v_rel instead
        of a noisy estimate; consumes no random numbers and leaves the state untouched.
        Returns the same ``info`` dict as :meth:`step`. Used by model-based baselines.
        """
        if not self._started:
            raise RuntimeError("call reset() before evaluate_nominal()")
        return self._evaluate(self._validate_action(action), stochastic=False)[0]


    # ------------------------------------------------------------------ #
    def step(
        self, action: Dict[str, np.ndarray]
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Execute one slot. Returns (state, reward, terminated, truncated, info)."""
        if not self._started:
            raise RuntimeError("call reset() before step()")
        if self._t >= self.p.steps_per_episode:
            raise RuntimeError("episode finished (truncated); call reset()")
        p = self.p
        act = self._validate_action(action)
        info, ctx = self._evaluate(act, stochastic=True)
        reward = info["diagnostic_reward"]
        # ---- advance the scenario ---------------------------------------
        self._advance(ctx["aoi_next"], ctx["phys"], ctx["E"], ctx["T"], ctx["v_hat"], ctx["sigma_v"],
                      ctx["q_delay"], ctx["viol"], ctx["b_dl"], ctx["f_sum"])
        self._t += 1
        truncated = self._t >= p.steps_per_episode
        return self._build_state(), reward, False, truncated, info

    # ------------------------------------------------------------------ #
    # Action helpers
    # ------------------------------------------------------------------ #
    def normalized_to_physical(
        self, split: np.ndarray, ap: np.ndarray, u: np.ndarray
    ) -> Dict[str, np.ndarray]:
        """Map normalised continuous actions u in [0,1]^(N x 10) to physical units.

        Eqs. (42)-(44) for c, r, f_loc and rho_gen. MEC, bandwidth and power
        entries are scaled to their system maxima; their coupled capacity
        constraints are enforced by the Phase-3 projector, not here.
        """
        u = np.asarray(u, dtype=float)
        if u.shape != (self.p.n_amm, len(CONTINUOUS_ORDER)):
            raise ValueError(f"u must have shape {(self.p.n_amm, len(CONTINUOUS_ORDER))}")
        col = {name: u[:, k] for k, name in enumerate(CONTINUOUS_ORDER)}
        rd, cp = self.p.radio, self.p.compute
        return {
            "split": np.asarray(split), "ap": np.asarray(ap, dtype=float),
            "c": rd.c_min + (1.0 - rd.c_min) * col["c"],
            "r": rd.r_min + (rd.r_max - rd.r_min) * col["r"],
            "f_loc": cp.f_loc_min_hz + (cp.f_loc_max_hz - cp.f_loc_min_hz) * col["f_loc"],
            "f_mec": cp.F_total_flops * col["f_mec"],
            "f_mec_gen": cp.F_total_flops * col["f_mec_gen"],
            "rho_gen": col["rho_gen"],
            "b_comm": rd.B_ul_max_hz * col["b_comm"],
            "b_sens": rd.B_ul_max_hz * col["b_sens"],
            "p_comm": rd.P_max_w * col["p_comm"],
            "p_sens": rd.P_max_w * col["p_sens"],
        }

    def sample_feasible_action(self, rng: Optional[np.random.Generator] = None) -> Dict[str, np.ndarray]:
        """Random action that respects domain, power, bandwidth, MEC, association
        and fronthaul limits by construction (test/diagnostic helper only).

        It does NOT guarantee URLLC, tracking, semantic, risk, queue-stability or
        C5 feasibility; those are reported as violations. The real repair operator
        is the Phase-3 feasibility projector.
        """
        rng = self._act_rng if rng is None else rng
        p, N, M, L = self.p, self.p.n_amm, self.p.n_ap, self.p.n_layers
        rd, cp = p.radio, p.compute
        split = rng.integers(0, L + 1, size=N)
        ap = np.zeros((N, M))
        for i in range(N):
            k = int(rng.integers(1, min(rd.max_aps_per_amm, M) + 1))
            ap[i, rng.choice(M, size=k, replace=False)] = 1.0

        max_bits = float(np.max(self.profile.output_bits[:L]))
        per_frame = max_bits * (rd.r_max if rd.fronthaul_per_second else 1.0)
        c_hi = float(np.clip(rd.fronthaul_capacity_bits / (N * per_frame), rd.c_min, 1.0))

        def shares(n: int) -> np.ndarray:
            return 0.5 / n + 0.5 * rng.dirichlet(np.ones(n))

        f_all = cp.F_total_flops * rng.uniform(0.6, 1.0) * shares(2 * N)
        f_mec, f_gen = f_all[:N].copy(), f_all[N:].copy()
        mask = self.limits.urllc_mask
        used = f_mec[mask].sum()
        if used > cp.F_urllc_flops:
            f_mec[mask] *= cp.F_urllc_flops / used
        b_ul = rd.B_ul_max_hz * rng.uniform(0.6, 1.0) * shares(N)
        b_frac = rng.uniform(0.6, 0.95, size=N)
        p_tot = rd.P_max_w * rng.uniform(0.3, 1.0, size=N)
        p_frac = rng.uniform(0.6, 0.95, size=N)
        return {
            "split": split, "ap": ap,
            "c": rng.uniform(rd.c_min, c_hi, size=N),
            "r": rng.uniform(rd.r_min, rd.r_max, size=N),
            "f_loc": rng.uniform(cp.f_loc_min_hz, cp.f_loc_max_hz, size=N),
            "f_mec": f_mec, "f_mec_gen": f_gen,
            "rho_gen": rng.uniform(0.0, 1.0, size=N),
            "b_comm": b_frac * b_ul, "b_sens": (1.0 - b_frac) * b_ul,
            "p_comm": p_frac * p_tot, "p_sens": (1.0 - p_frac) * p_tot,
        }

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _validate_action(self, action: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        missing = [k for k in ACTION_KEYS if k not in action]
        if missing:
            raise KeyError(f"action is missing keys: {missing}")
        N, M = self.p.n_amm, self.p.n_ap
        out: Dict[str, np.ndarray] = {}
        for key in ACTION_KEYS:
            arr = np.asarray(action[key])
            expected = (N, M) if key == "ap" else (N,)
            if arr.shape != expected:
                raise ValueError(f"action['{key}'] must have shape {expected}, got {arr.shape}")
            if key == "split":
                out[key] = self.profile.check_split(arr)
            else:
                arr = arr.astype(float)
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"non-finite entries in action['{key}']")
                out[key] = arr
        return out

    def _physical_view(self, act: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Domain-clipped copy of the action used for the physics only.

        The RAW action is what constraint checks see, so out-of-domain actions are
        reported (``violations['domain']``) rather than silently accepted.
        """
        rd, cp = self.p.radio, self.p.compute
        phys = {
            "c": np.clip(act["c"], rd.c_min, 1.0),
            "r": np.clip(act["r"], rd.r_min, rd.r_max),
            "f_loc": np.clip(act["f_loc"], cp.f_loc_min_hz, cp.f_loc_max_hz),
            "rho_gen": np.clip(act["rho_gen"], 0.0, 1.0),
            "a": (act["ap"] > 0.5).astype(float),
        }
        for key in ("f_mec", "f_mec_gen", "b_comm", "b_sens", "p_comm", "p_sens"):
            phys[key] = np.maximum(act[key], 0.0)
        clipped = np.zeros(self.p.n_amm, dtype=bool)
        for key in ("c", "r", "f_loc", "rho_gen", "f_mec", "f_mec_gen",
                    "b_comm", "b_sens", "p_comm", "p_sens"):
            clipped |= phys[key] != act[key]
        return phys, clipped

    def _update_gamma_bar(self) -> None:
        ch = self.p.channel
        dist = dynamics.distances(self.amm_pos, self.ap_pos)
        self._gamma_bar = channel.large_scale_gain(
            dist, ch.ref_gain_db, ch.path_loss_exponent, ch.min_distance_m, self.shadow_db)

    def _draw_objects(self) -> dynamics.ObjectBatch:
        sem = self.p.semantic
        return dynamics.generate_objects(
            self.rng, self.p.n_amm, sem.n_objects, self.classes, sem.v_rel_range, sem.size_range)

    def _advance(self, aoi_next, phys, E, T, v_hat, sigma_v, q_delay, viol, b_dl, f_sum) -> None:
        p = self.p
        self.aoi = aoi_next
        self.amm_pos = dynamics.step_amm_positions(
            self.rng, self.amm_pos, p.channel.amm_speed_mps,
            p.mission.slot_duration_s, p.channel.area_size_m)
        self.shadow_db = dynamics.step_shadowing(
            self.rng, self.shadow_db, p.channel.shadowing_corr, p.channel.shadowing_std_db)
        self._update_gamma_bar()
        self._objects = self._draw_objects()
        self._prev = {
            "energy": E, "latency": T, "v_hat": np.mean(np.abs(v_hat), axis=1),
            "sigma_v": sigma_v, "queue_delay": q_delay, "f_mec": phys["f_mec"],
            "ap_load": viol["fronthaul_load"] / p.radio.fronthaul_capacity_bits,
            "mec_load": f_sum / p.compute.F_total_flops,
            "b_avail": np.array([
                p.radio.B_ul_max_hz - np.sum(phys["b_comm"] + phys["b_sens"]),
                p.radio.B_dl_max_hz - np.sum(b_dl)]),
            "p_rem": p.radio.P_max_w - (phys["p_comm"] + phys["p_sens"]),
        }

    def _task_summary(self) -> np.ndarray:
        """z_task per AMM: [#objects, #critical objects, critical priority weight]."""
        crit = self._objects.take(self.classes.critical)
        weight = self._objects.take(self.classes.weight)
        return np.stack([
            np.full(self.p.n_amm, float(crit.shape[1])),
            crit.sum(axis=1).astype(float),
            (weight * crit).sum(axis=1),
        ], axis=1)

    def _gain_db(self) -> np.ndarray:
        return 10.0 * np.log10(np.maximum(self._gamma_bar, 1e-300))

    def _global_layout(self) -> List[Tuple[str, int]]:
        N, M = self.p.n_amm, self.p.n_ap
        return [
            ("channel_gain_db", N * M), ("Q_energy", N), ("Q_aoi", N), ("aoi", N),
            ("mec_queue_delay", N), ("mec_alloc", N), ("ap_load", M), ("v_hat", N),
            ("sigma_v", N), ("bandwidth_avail", 2), ("power_headroom", N),
            ("prev_energy", N), ("prev_latency", N), ("task", 3 * N),
        ]

    def _build_state(self) -> Dict[str, np.ndarray]:
        pv = self._prev
        gdb = self._gain_db()
        task = self._task_summary()
        local = np.concatenate([
            gdb,                                                 # CSI estimate (large-scale gain)
            self.aoi[:, None], self.q_energy[:, None], self.q_aoi[:, None],
            pv["energy"][:, None], pv["latency"][:, None],
            pv["v_hat"][:, None], pv["sigma_v"][:, None],
            np.tile(pv["ap_load"], (self.p.n_amm, 1)),           # AP load indicators
            np.full((self.p.n_amm, 1), pv["mec_load"]),          # MEC load indicator
            task,
        ], axis=1)
        glob = np.concatenate([
            gdb.ravel(), self.q_energy, self.q_aoi, self.aoi, pv["queue_delay"],
            pv["f_mec"], pv["ap_load"], pv["v_hat"], pv["sigma_v"], pv["b_avail"],
            pv["p_rem"], pv["energy"], pv["latency"], task.ravel(),
        ])
        if local.shape[1] != self.obs_dim or glob.shape[0] != self.global_dim:
            raise RuntimeError("state layout mismatch")  # internal consistency check
        self._assert_finite(local=local, glob=glob)
        return {"global": glob, "local": local}

    @staticmethod
    def _assert_finite(**arrays: np.ndarray) -> None:
        """Fail loudly (naming the quantity) instead of masking NaN/Inf."""
        for name, arr in arrays.items():
            if not np.all(np.isfinite(arr)):
                raise FloatingPointError(f"non-finite values in '{name}': {arr}")
