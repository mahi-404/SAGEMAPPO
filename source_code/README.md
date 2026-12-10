# SAGE-MAPPO

Simulation/research implementation of **SAGE-MAPPO** (Lyapunov-guided
primal-dual hybrid multi-agent PPO) for the **SAGE-Split** problem:
ISAC-enabled cell-free split-inference orchestration for Industry 5.0
autonomous mobile manipulator (AMM) swarms.

The SAGE-Split paper is the source of truth for the system model and
equations. Any value the paper does not specify lives in
`config/config.yaml` and is an **implementation/simulation parameter**, not a
paper-derived value. SAGE-MAPPO is a learned solver for a nonconvex hybrid
problem; it is not claimed to be globally optimal.

## Split-point convention

`s = 0` raw-frame offload, `0 < s < L` split inference, `s = L` fully local.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Verify the setup:

```bash
python -c "from utils.seed import set_seed; set_seed(42); print('OK')"
pytest -q
```

Run all commands from the repository root.

## Project status

Work proceeds phase by phase, each gated on passing tests.

| Phase | Description | Status |
|-------|-------------|--------|
| 0 | Project setup | done |
| 1 | Mathematical environment | done (awaiting approval) |
| 2 | Lyapunov and primal-dual layer | done (awaiting approval) |
| 3 | Feasibility projection | done (awaiting approval) |
| 4 | Actor and critic | done (awaiting approval) |
| 5 | PPO / MAPPO | done (awaiting approval) |
| 6 | Complete SAGE-MAPPO | done (awaiting approval) |
| 7 | Baseline 1: Lyapunov + Greedy | done (awaiting approval) |
| 8 | Baseline 2: Independent PPO | done (awaiting approval) |
| 9 | Baseline 3: Rule-based Heuristic | done (awaiting approval) |
| 10 | Optional Random feasible baseline | done (awaiting approval) |
| 11 | Evaluation metrics | done (awaiting approval) |
| 12 | Experiment matrix, graphs, V experiment | done (awaiting approval) |
| 13 | Ablation study | done (awaiting approval) |
| 14 | Scalability | pending |

## Phase 1 modelling notes (paper ambiguities, flagged)

Equation numbers refer to the SAGE-Split paper. Where the text is ambiguous the
literal/standard reading is implemented and listed here; none was changed silently.

| Item | Decision |
|------|----------|
| Eq. (7) indicator scope | `I{s<L}` applied to every offload-only term (uplink, generative, remote compute, downlink, MEC queue). |
| Eq. (9) bracket | `E = r*dT*[C_loc/eta*kappa*f^2 + I{s<L}(p_comm*D/R + p_sens/r)] + P_idle*dT` (the only dimensionally consistent reading). Sensing energy is therefore charged only when `s<L`; `env.mission.sensing_energy_always` charges it for all splits. |
| Eq. (15) | `Delta' = (Delta + dT)(1 - I) + T*I`. Success `I = 1{T <= tau_max}` with realised (faded) latency. |
| Eq. (2) fronthaul | Literal `sum_i a_i^m D_tx_i <= C_fh` (bits per frame). `env.radio.fronthaul_per_second: true` multiplies by the frame rate instead. |
| Eq. (13) | `|v_hat|` is used (the paper writes `v_hat`; velocity can be signed). |
| Eq. (11) | Fidelity is not clipped to 1, as in the paper. |
| Eq. (10) | Only `xi(0)=xi(L)=1` is specified; intermediate `xi(s)` are config values. |
| Eq. (16) | Cell-free gain: the deterministic equivalent uses the aggregate large-scale gain `gamma_bar = sum_m a^m gamma_bar^m` as a single exponential, as the paper's single `gamma_bar` implies. Realised fading is sampled per AP. |
| Eq. (16) | The latency outside the uplink uses the nominal (mean-gain) downlink rate. |
| Downlink | `b_dl` and the downlink power are not decision variables in the paper: `b_dl = B_dl_max/N`, power from config. |
| `C^gen`, `S_meta`, `I_ul`, `P^rem` | Symbols not numerically defined in the paper: config values (`P^rem` = remaining uplink power headroom). |
| Observation (37) | CSI is the large-scale gain (dB); instantaneous fading is not observed. |
| URLLC violation scale | Raw `g_url` (Eq. (25)) is in channel-gain units (~1e-9), with `h_th` capped at `h_th_cap` for guaranteed outage. A relative diagnostic `url_norm = min(g/h_max, cap)` is also returned. Normalisation for the reward is a Phase-2 decision. |
| Virtual queues | Part of the state, but the update rules and reward are Phase 2; the environment exposes `set_virtual_queues`. |

## Phase 2 notes (Lyapunov / primal-dual)

| Item | Decision |
|------|----------|
| Queues, Eqs. (19)-(20) | `Q <- [Q + x - budget]^+`; the AoI queue uses the current `Delta_{i,t}` (before the Eq. (15) update), as written. |
| Reward order | `r_L` and `r_SAGE` use `Q(t)`; queues are updated afterwards (Algorithm 2). |
| Eq. (35) decay | With `G_hat = 0` a multiplier only shrinks by `eta_lambda * tolerance` per update, so a violated constraint's multiplier relaxes slowly. This follows the paper's equation; no extra decay was added. |
| **G_url definition (deviation)** | `primal_dual.url_violation` is `normalized` by default: `mean_i min([h_th - h_max]^+ / h_max, url_norm_cap)`. This is **not** the paper's Eq. (25)/(29), whose raw value is in channel-gain units (~1e-9, or the `h_th_cap` when outage is certain). Set `url_violation: raw` for the literal form. |
| Energy budget | `env.mission.p_budget_w` was tightened from 4.0 to 2.5 W: under random actions the mean energy is ~2.6 J/slot, so at 4 W the energy queue was almost never active. |

## Phase 3 notes (feasibility projection, paper Eqs. (46)-(52))

| Item | Decision |
|------|----------|
| Order | domain clip, power (Eq. 47), bandwidth (Eq. 48), MEC with URLLC reserve (Eq. 49), AP association (score > 0.5, top `M_max`, ties by gain), fronthaul repair, latency/queue repair, local fallback. |
| Capacity projection | `feasibility.projection: simplex` is the Euclidean projection onto the capped simplex; `proportional` rescales. Simplex can zero small allocations. Capacities hold strictly (relative slack `eps`). |
| Latency repair ladder | lower frame rate (closed form), boost MEC share from spare capacity, switch generative reconstruction off, try other splits by distance, then local fallback (`f_loc = f_max`, no APs/MEC/comm, `rho_gen = 0`). The "generative off" rung and `f_loc = f_max` fallback go slightly beyond the repairs the paper lists. |
| Closed forms | With `K = C_rem/f_mec`, `T0 = T1 + K`: max feasible rate `r = 2/(B + sqrt(B^2 - 4A))`, `A = K*T0 - K^2/2`, `B = K + T0`. |
| Queue stability | `rho <= 1 - rho_margin` is implied by the repaired deadline (tested); the margin is an equivalent mutant. |
| Eq. (11) loophole | Fidelity is not conditioned on offloading, so `s = L` with `rho_gen > 0` would give free fidelity; closed by `zero_gen_when_local`. |
| Nominal vs realised | The projection guarantees feasibility under mean-gain (nominal) channels. Realised Rayleigh fading can still miss C5 (about 26% of AMM-steps vs 56% unprojected at N=3). |

## Phase 4 notes (actor / critic)

| Item | Decision |
|------|----------|
| Actor | One shared `HybridActor` for all AMMs; input is the local observation only (decentralised execution). Heads: split `Categorical(L+1)`, AP scores, 10 squashed-Gaussian continuous values. |
| AP head | One logit per AP, sampled as independent Bernoullis; the projector then enforces `M_max`, fronthaul and "at least one AP when offloading". The paper only says "scores followed by feasibility selection", so the Bernoulli form is an implementation choice. |
| Continuous head | `u = (tanh(z)+1)/2`, `z ~ Normal(mu, sigma)`, mapped to physical units by `env.normalized_to_physical`. The stored raw action is `z` so the density is re-evaluated exactly (change of variables, stable log-Jacobian). |
| Joint log-prob | `logp_split + logp_ap + logp_cont`, computed explicitly (spec 9.5). The log-prob refers to the RAW sampled action, not the projected one. |
| Entropy | `H(split) + sum H(Bernoulli) + sum H(Normal)`. The continuous term is the entropy of the PRE-squash Gaussian, a differentiable surrogate (the exact squashed entropy has no closed form). |
| Critic | `CentralizedCritic`: global state -> scalar `V`. Training only. |
| Input scaling | The raw state spans about -90 dB to 2e11 (FLOPs), so both networks standardise inputs with a `RunningNormalizer`. It changes only on an explicit `update` (the Phase-5 trainer), never in `forward`. Not in the paper. |
| Sizes / init | `model:` block of the config: hidden 128x128 (actor), 256x256 (critic), tanh, orthogonal init (policy-head gain 0.01, value-head 1.0). All implementation parameters. |

## Phase 5 notes (PPO / MAPPO)

| Item | Decision |
|------|----------|
| Buffer | `RolloutBuffer` stores global state, local observations, RAW actions (split, AP sample, pre-squash z), EXECUTED (projected) actions, log-probs of the raw action, rewards, the four constraint costs, values, next state, terminated/truncated. |
| TD / GAE | `delta_t = r_t + gamma (1-terminated_t) V(x_{t+1}) - V(x_t)`; `A_t = delta_t + gamma lambda (1-episode_end_t) A_{t+1}`; critic target `R_t = A_t + V(x_t)`. The environment only truncates (fixed horizon), so episode ends bootstrap from `V(next state)` while the recursion is cut at the boundary. |
| PPO | Clipped objective on the joint ratio `pi_theta/pi_theta_old` (log-probs of the raw sampled action), entropy bonus, critic MSE, grad-norm clipping, optional `target_kl` early stop. Minibatches are whole slots (all N AMMs of a slot together). |
| MAPPO | One shared actor, local observations only; critic on the global state; the shared team reward gives every AMM in slot t the same advantage `A_t`. |
| Advantage normalisation | Over the whole rollout (implementation choice). |
| Normalisers | Fitted on `warmup_steps` random feasible steps before training and refreshed AFTER each PPO update, so old log-probs stay valid inside an update. |
| Reward (Phase 5 only) | The Phase-1 diagnostic reward; `reward_fn` is the plug-in point for the Phase-6 Lyapunov / primal-dual reward. |
| Checkpoints | `actor.pt, critic.pt, optimizer_actor.pt, optimizer_critic.pt, meta.json` via `utils.checkpoint`. |
| Value targets | Raw returns were too large for the critic to fit (value loss about 1e4). Fixed in Phase 6 with a `ValueNormalizer` (see below). |

## Phase 6 notes (complete SAGE-MAPPO, `training/train_sage_mappo.py`)

Run: `python -m training.train_sage_mappo --out results/sage_mappo/default/42`.

| Item | Decision |
|------|----------|
| Slot order | observe, sample, joint raw action, projection, execute, `r_L` (with `Q(t)`), `r_SAGE = r_L - sum lambda G`, store, update energy queue, update AoI queue. Verified by an event trace in the tests. |
| Rollout order | When H transitions are stored: GAE, returns, K PPO epochs, average constraint violations, dual update (Eq. 35), clear buffer. The duals are therefore constant within a rollout and the rewards use the multipliers from before the update. |
| Next state | The queues advance after the transition is stored, but the stored `x_{t+1}` is overwritten with the state containing `Q(t+1)` (`update_last_next_glob`) so bootstrapping sees the right queues. |
| Value normalisation | `ValueNormalizer` (debiased EMA, as in MAPPO's ValueNorm): the critic regresses normalised returns, GAE uses real units via `critic.value`. Not in the paper; needed because `r_L` is O(V * utility) ~ 1e3. Value loss fell from about 1e4 to about 1. |
| Queues across episodes | `lyapunov.reset_queues_each_episode: false` (default) follows Algorithm 2 literally (queues initialised once). **Open decision**, see below. |
| Total length | `ceil(EPISODES * STEPS_PER_EPISODE / ROLLOUT_HORIZON)` rollouts unless `--iterations` is given. |
| Outputs | `train_log.csv`, `config.yaml`, `dual_variables.json`, `checkpoint/{actor,critic,optimizer_actor,optimizer_critic}.pt` + `meta.json`. |

### Diagnostic runs (single seed 42, 79 rollouts = about 10k slots, first 10 vs last 10 rollouts)

| Setting | utility | energy (J, budget 2.5) | AoI (s, limit 0.5) | delivery | `G_url` | mean `Q^E` / `Q^Delta` |
|---|---|---|---|---|---|---|
| Queues persist (spec-literal, default) | 2.83 to 2.22 | 3.80 to 2.43 | 0.45 to 0.73 | 0.73 to 0.60 | 2.92 to 4.20 | 857 to 4950 / 16 to 2595 |
| Queues reset each episode | 2.81 to 3.09 | 3.86 to 3.24 | 0.47 to 0.35 | 0.73 to 0.78 | 2.94 to 2.58 | 71 to 46 / 5.1 to 1.2 |
| V = 10 (persist) | 2.81 to 2.25 | 3.82 to 2.31 | 0.46 to 0.60 | 0.73 to 0.62 | 2.93 to 3.91 | 856 to 4860 / 17 to 1034 |
| V = 1000 (persist) | 2.83 to 2.45 | 3.82 to 2.61 | 0.46 to 0.59 | 0.73 to 0.67 | 2.96 to 3.52 | 866 to 5657 / 27 to 1430 |

Reference points (300 steps, env's feasible sampler): random feasible gives E 2.70, AoI 0.38, delivery 0.76, U 3.44; a fixed split s=1 gives E 1.60, AoI 0.06, delivery 1.00, U 4.37. A better operating point exists but is not found within 10k slots.
Reading: with persistent queues, the large backlog built during the early near-random phase barely drains (rate = slack per slot), so the reward is dominated by stale queue terms. Single seed, short run: indicative, not conclusive.

## Phase 7 notes (Lyapunov + Greedy baseline, `baselines/`)

Run: `python -m training.run_greedy --episodes 5 --out results/lyapunov_greedy/default/42`.

| Item | Decision |
|------|----------|
| No learning | No neural network, no PPO. It does use the Lyapunov queues `Q(t)` through the Eq. (23) objective. |
| Per slot | Observe, enumerate a discrete candidate set, make each candidate feasible with the Phase-3 projector, score it with the Lyapunov objective, keep the best. |
| Search | A full joint grid is exponential, so the search is coordinate ascent: for each AMM, each dimension in `greedy.stages` (split + AP count, compression, frame rate, local CPU, generation strength, bandwidth, MEC, communication power, sensing power) is varied over its levels with the rest fixed; every candidate is scored on the JOINT system. The search starts from all-local. About 67 evaluations per slot at N=3, about 0.1 s per slot. Level sets are implementation parameters (`greedy:` block). |
| Nominal evaluator | New `SAGESplitEnv.evaluate_nominal`: the same equations as `step` with the mean channel gain and noiseless velocity estimate, no random draws, no state change. `step` was refactored to share this code (`_evaluate`); a 60-step trajectory is bit-identical before and after. |
| Information advantage | The baseline knows the model equations and sees the current scene objects, but not the realised fading or sensing noise. The learned policies see less, so comparisons against SAGE-MAPPO are conservative. |
| Safety | A candidate is feasible if its nominal safety excess `sum_k max(0, G_k - tol_k)` is at most `greedy.safety_slack`. Feasible beats infeasible; among feasible the larger Lyapunov reward wins; if none is feasible the smaller excess wins. There are no dual variables in this baseline. |
| **Eq. (23) AoI term** | Eq. (23)/(20) use the AoI of the CURRENT slot, so one slot's action cannot change that term; a myopic controller would ignore the AoI queue entirely. `greedy.aoi_term: next` (default) uses the predicted next-slot AoI; `current` is the literal form. (Test: with `current` the AoI queue cannot change the decision.) |
| Shared runner | `baselines/runner.py` runs any policy through the same slot loop as SAGE-MAPPO (same queue updates, same Eq. (23) reward with `Q(t)`, same cost aggregates) so the baselines are directly comparable. |
| `physical_ok` | A strict per-slot flag on the REALISED faded channel. C5 (`T <= 1/r`) is only guaranteed nominally, and a controller that plans on the mean channel pushes the frame rate to that boundary, so fading breaks it in most slots (about 54 of 60) while the actual deadline `tau_max` is met (delivery 1.0). Report delivery and the individual constraints instead of `physical_ok` when comparing methods. |

### First results (5 episodes of 100 slots, seed 42, same scenarios as the random reference)

| | r_L | utility | energy (J) | AoI (s) | delivery | `G_url` | runtime / slot |
|---|---|---|---|---|---|---|---|
| Lyapunov + Greedy | 1701 | 5.75 | 1.69 | 0.053 | 1.00 | 0.00 | 0.11 s |
| random feasible (3 ep.) | 976 | 3.45 | 2.70 | 0.385 | 0.76 | 2.75 | 0.001 s |
| fixed split 1 (3 ep.) | 1293 | 4.39 | 1.60 | 0.065 | 0.99 | 0.26 | 0.001 s |

## Phase 8 notes (Independent PPO, `baselines/independent_ppo.py`)

Train: `python -m training.train_independent_ppo --out results/independent_ppo/default/42`.

| Item | Decision |
|------|----------|
| Structure | One actor AND one critic per AMM, no parameter sharing, each with its own optimiser, normalisers and rollout buffer. The critic `V_i(o_i)` (`LocalCritic`) sees only the agent's own local observation. |
| Removed vs SAGE-MAPPO | No global critic, no primal-dual multipliers (safety costs are logged, never rewarded), no Lyapunov queues (not in the reward; the queue columns of the observation stay 0). Verified by tests, including a source scan. |
| Kept identical | Environment, action space, network sizes, the whole `ppo:` block (so GAE, clipping, epochs, value normalisation), training length (`ceil(EPISODES*STEPS_PER_EPISODE/H)` rollouts) and the Phase-3 projector. The projector is part of the action interface here so that executed actions respect capacity; SAGE-MAPPO's projector ablation is Phase 13. |
| Reward | `independent_ppo.reward: individual` (default): `r_i = U_i - omega_E E_i`. `team` gives everyone the sum. The paper does not define this baseline's reward; this is the base mission objective without Lyapunov terms. |
| Evaluation | `IndependentPPO.as_policy(deterministic=...)` plugs into `baselines.runner.run_policy`. |

### First results (seed 42, 79 rollouts about 10k slots; evaluation on 3 episodes, seed 11, same scenarios as the Phase 7 table)

| | r_L | utility | energy (J, budget 2.5) | AoI (s) | delivery | `G_url` |
|---|---|---|---|---|---|---|
| Independent PPO, sampled actions | -1121 | 3.22 | 4.25 | 0.41 | 0.77 | 2.59 |
| Independent PPO, deterministic | -1371 | 4.72 | 3.84 | 0.22 | 0.90 | 1.30 |
| Lyapunov + Greedy (Phase 7) | 1701 | 5.75 | 1.69 | 0.05 | 1.00 | 0.00 |
| random feasible (Phase 7) | 976 | 3.45 | 2.70 | 0.39 | 0.76 | 2.75 |

During training reward rose 2.67 to 2.96 and delivery 0.74 to 0.81, but energy rose too (3.9 to 4.5 J): nothing in this baseline's reward or observation carries the energy budget, so the Lyapunov reward (which charges the energy queue) is very negative. Single seed; indicative only.

## Phase 9 notes (rule-based heuristic, `baselines/heuristic.py`)

Run: `python -m training.run_heuristic --episodes 5` (the greedy runner moved to `python -m training.run_greedy`, matching the spec layout).

| Item | Decision |
|------|----------|
| Rules | R1 energy pressure to fully local; R2 good channel AND MEC capacity to offload (`split_offload`), otherwise `split_default`; R3 MEC overloaded to more local layers; R4 AP overloaded to the next feasible AP; R5 high AoI to a higher frame rate (within limits); R6 fidelity below the C3 threshold to less compression (higher `c`); R7 hallucination risk high to less generative strength. Every threshold is in `heuristic:` of the config. |
| What it is | Deterministic: no randomness, no learning, no search, no Lyapunov queues, no model equations. It reads the local observation and, through the new optional `update(info)` runner hook, last slot's measured fidelity and risk (critical objects only, as in C3/C4). Resources are split in equal shares; the Phase-3 projector makes the action feasible, as for every method. |
| Statefulness | `c` and `rho_gen` move by a fixed step per slot while R6/R7 hold and relax back to their base value afterwards. |
| Precedence | Energy pressure (R1) wins over the AoI boost (R5), reading "within limits" as including the energy limit (`aoi_boost_under_energy_pressure: false`). |
| **Default correction (disclosed)** | The first run used `r_base_frac: 0.5` and `f_loc_frac: 1.0`. In this environment local compute energy scales with frame rate x CPU^2, so R1 ("go local") then RAISED energy to 8.5 J (3.4x the budget) and trapped the controller in local mode (R1 fired in 297 of 300 slots). That is a broken default, not a tuning choice, so the defaults became a lean base frame rate (`r_base_frac: 0.0`, raised by R5 on demand), local CPU set from the deadline (`f_loc_frac: 0.7`, about 1.55 GHz is 80% of the full-local deadline) and the R1-over-R5 precedence above. Both versions were run once on the same scenarios (no sweep, no other values tried); no choice was made by comparison with any other method. |
| Known behaviour | The MEC load signal is the ALLOCATED fraction. Because the heuristic splits MEC equally among all AMMs, the signal reads 100% once everyone offloads, so R3 (MEC overloaded) fires in about 99% of slots and the effective split is 3. Left as is. |

### First results (5 episodes of 100 slots, seed 42)

| | r_L | utility | energy (J, budget 2.5) | AoI (s) | delivery | `G_url` | `G_trk` | runtime / slot |
|---|---|---|---|---|---|---|---|---|
| Heuristic (final defaults) | 930 | 3.20 | 1.97 | 0.078 | 1.00 | 0.00 | 0.097 | 0.003 s |
| Heuristic (first defaults, 3 ep.) | -14624 | 4.87 | 8.47 | 0.072 | 1.00 | 0.00 | 0.002 | n/a |
| Lyapunov + Greedy | 1701 | 5.75 | 1.69 | 0.053 | 1.00 | 0.00 | 0.000 | 0.11 s |

## Phase 10 notes (optional random baseline, `baselines/random_baseline.py`)

Run: `python -m training.run_random --episodes 5`. A sanity check only: it must not be presented as a competitor.

| Item | Decision |
|------|----------|
| Actions | Raw actions drawn uniformly (split on {0..L}, each AP selected with `random_baseline.ap_prob`, every normalised continuous value uniform on [0, 1]) and passed through the Phase-3 projector. These raw actions are almost always infeasible before projection, unlike `SAGESplitEnv.sample_feasible_action`, which is feasible by construction and was only used for diagnostics so far. |
| Randomness | The policy owns its generator (`experiment.seed + random_baseline.seed_offset`), so it never touches the environment's stream: every method sees identical scenarios. |

### Non-learning methods side by side (5 episodes of 100 slots, seed 42; learned methods are compared in Phase 11)

| | r_L | utility | energy (J, budget 2.5) | AoI (s) | delivery | `G_url` | runtime / slot |
|---|---|---|---|---|---|---|---|
| Lyapunov + Greedy | 1701 | 5.75 | 1.69 | 0.053 | 1.00 | 0.00 | 0.11 s |
| Heuristic | 930 | 3.20 | 1.97 | 0.078 | 1.00 | 0.00 | 0.003 s |
| Random + projector | -2119 | 2.47 | 4.09 | 0.464 | 0.73 | 2.86 | 0.002 s |

All numerical environment parameters in `config/config.yaml` are simulation
assumptions. They were chosen only so that no single split dominates (so the learning
problem is non-trivial); they are not tuned for any algorithm and make no claim of 5G realism.

## Phase 11 notes (evaluation, `evaluation/`, `training/evaluate_all.py`)

* **Metrics** (`evaluation/metrics.py`), computed from the same per-slot records for every method: mission utility, reward (Lyapunov r_L, Eq. 23, and diagnostic U-wE), energy, AoI, latency, IoU, risk, delivery success, URLLC/tracking/semantic/risk violation rates (fraction of AMMs for C1, of critical objects for C2-C4), constraint satisfaction rate (slots where all four aggregates G are within `primal_dual.tolerance`), MEC/bandwidth/AP utilization, offload fraction, MEC-unstable flag, and queue stability (per-episode growth rate of Q^E+Q^Delta, stable if <= `evaluation.queue_rate_tol`).
* **Statistics:** mean, sample std (ddof=1) and 95% t-CI across seeds; with n=1 std/CI are NaN, never 0.
* **Protocol:** scenario seed = `eval_seed_offset` + seed (disjoint from training), identical for all methods (environment stream is policy-independent). Learned policies are reported in BOTH modes (`[deterministic]`, `[sampled]`); they differ a lot, so neither is hidden. `physical_ok` is not used for comparison.
* **Caveat for the table below:** SAGE-MAPPO and Independent PPO are single training runs (seed 42, ~10k steps); the +- is the CI across 3 evaluation scenario seeds x 5 episodes, NOT across training seeds. Training-seed variation is added in Phase 12.
* SAGE-MAPPO here is the carry-over-queue default run; it is **not** shown to beat the baselines. The reset-each-episode variant is still to be reported in Phase 12 (open decision).
* Run: `python -m training.evaluate_all --sage-dir results/sage_mappo/default/42 --ippo-dir results/independent_ppo/default/42` (about 4.5 min, results in `results/evaluation/default/`).

| method | mission_utility | reward_lyapunov | energy_j | aoi_s | delivery_success | viol_urllc | viol_tracking | viol_semantic | constraint_satisfaction | queue_growth_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| lyapunov_greedy | 5.8±0.12 | 1.72e+03±36 | 1.78±0.07 | 0.0528±0.0025 | 1±0 | 0±0 | 0.000178±0.00076 | 0±0 | 0.999±0.0029 | -0.000713±0.0019 |
| heuristic | 3.23±0.096 | 940±29 | 1.97±0.0024 | 0.078±0.00012 | 1±0 | 0±0 | 0.406±0.019 | 0±0 | 0.034±0.0099 | -0.00929±0.0023 |
| random | 2.5±0.095 | -2.11e+03±40 | 4.1±0.024 | 0.466±0.018 | 0.73±0.0067 | 0.288±0.0044 | 0.358±0.033 | 0.244±0.011 | 0.012±0.0086 | 1.65±0.018 |
| sage_mappo[deterministic] | 4.14±0.31 | -5.64e+03±2.8e+03 | 3.82±0.18 | 0.339±0.38 | 0.902±0.074 | 0.119±0.073 | 0.0773±0.043 | 0.0127±0.01 | 0.434±0.14 | 1.86±0.37 |
| sage_mappo[sampled] | 2.84±0.11 | -4.12e+03±1.4e+02 | 4.63±0.12 | 0.473±0.052 | 0.73±0.026 | 0.293±0.025 | 0.284±0.033 | 0.192±0.033 | 0.046±0.031 | 2.22±0.12 |
| independent_ppo[deterministic] | 4.88±0.17 | -5.39e+03±4.5e+02 | 4.11±0.09 | 0.136±0.025 | 0.941±0.02 | 0.0769±0.021 | 0.0657±0.02 | 0.00417±0.0061 | 0.551±0.095 | 1.74±0.055 |
| independent_ppo[sampled] | 3.26±0.1 | -2.25e+03±2.7e+02 | 4.14±0.12 | 0.349±0.05 | 0.792±0.029 | 0.229±0.023 | 0.256±0.011 | 0.136±0.03 | 0.0693±0.013 | 1.65±0.11 |

## Phase 12 notes (experiment matrix, graphs, V sweep)

* **Run:** `python -m experiments.run_all_experiments --experiment main` (seeds 42, 43, 44; `--resume` skips finished runs) and `python -m experiments.hyperparameter_v` (V in {10, 50, 100, 500, 1000}, 3 seeds, both SAGE-MAPPO queue variants). Lyapunov+Greedy was re-run per V for **seed 42 only** (`experiments/greedy_v_seed42.py`). `python -m visualization.plot_all_results` regenerates every figure in `results/figures/`.
* **Layout:** `results/<algorithm>/<experiment>/<seed>/` with `config.yaml`, `manifest.json` (spec section 22 record), `train_log.csv`, `checkpoint/`, `eval.json`. Runs are never overwritten (`FileExistsError`). SAGE-MAPPO with queues reset each episode is stored as experiment `<name>_reset_queues`.
* **Training budget:** 100 episodes x 100 steps = about 10k env steps per learned run (about 65 s on one core). Short, so learned methods are probably under-trained; absolute numbers say nothing about their ceiling.
* **Protocol:** every run is evaluated on scenarios disjoint from training (seed + 10000), under both queue protocols (`carry`, `reset`) and in deterministic and sampled mode. Tables below use `carry` + `deterministic`; all combinations are in `results/main_tables.md` and the figure file names.
* **Statistics:** mean ± 95% t-CI over the 3 training seeds (n=3, so CIs are wide).
* **Not in this phase:** Graphs 1-3 and 5-11 *vs number of AMMs* need training at N in {2, 3, 5, 10} (Phase 14). Here they exist at the default N=3 as bar charts (`g01`-`g11`); `visualization.plots.line_with_ci` is ready for the N sweep. Graph 4 uses each method's own training reward (SAGE-MAPPO r_L; Independent PPO's individual reward), which are NOT comparable, so Graph 12 compares shared quantities (utility, energy, AoI, G_url).
* **Findings (3 seeds, short training; indicative):**
  * Lyapunov+Greedy is best on every measure. No learned method matches it.
  * SAGE-MAPPO with queues reset each episode is the best learned variant on constraints and energy (energy 1.9 J, queue stable); Independent PPO has similar utility but overspends energy (4.4 J) and its queues grow.
  * SAGE-MAPPO with carried-over queues is worse and very seed-dependent. Its *training* energy falls (about 2.3 J at the end of training, Graph 12) while its evaluation energy is high (4.6 J); I have not diagnosed this gap.
  * Sampled evaluation of learned policies is far worse than deterministic for all of them.
  * V sweep: no clean monotone utility-vs-constraint trade-off for the learned SAGE-MAPPO (V=100 is best in the reset variant, V=10 clearly worst, which is the opposite of 'small V = fewer violations'). Greedy shows only a tiny rise in utility and energy with V. With 3 seeds and 10k steps, differences between V=50..1000 are within noise. No V is claimed optimal.

### Main results (carry protocol, deterministic)

| method | n | mission_utility | energy_j | aoi_s | delivery_success | viol_urllc | viol_tracking | viol_semantic | constraint_satisfaction | queue_growth_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| sage_mappo | 3 | 3.82 ± 1.7 | 4.57 ± 1 | 0.442 ± 1.1 | 0.821 ± 0.41 | 0.185 ± 0.4 | 0.153 ± 0.22 | 0.000169 ± 0.00073 | 0.339 ± 0.45 | 2.33 ± 1.8 |
| sage_mappo_reset | 3 | 4.68 ± 0.31 | 1.91 ± 0.9 | 0.136 ± 0.031 | 0.94 ± 0.023 | 0.0829 ± 0.13 | 0.0724 ± 0.063 | 0.000206 ± 0.00045 | 0.399 ± 0.48 | 0.00307 ± 0.012 |
| independent_ppo | 3 | 4.72 ± 0.41 | 4.38 ± 0.21 | 2.53 ± 10 | 0.904 ± 0.16 | 0.107 ± 0.14 | 0.106 ± 0.16 | 0.00193 ± 0.0044 | 0.505 ± 0.16 | 4.4 ± 11 |
| lyapunov_greedy | 3 | 5.8 ± 0.12 | 1.78 ± 0.07 | 0.0528 ± 0.0025 | 1 ± 0 | 0 ± 0 | 0.000178 ± 0.00076 | 0 ± 0 | 0.999 ± 0.0029 | -0.000713 ± 0.0019 |
| heuristic | 3 | 3.23 ± 0.096 | 1.97 ± 0.0024 | 0.078 ± 0.00012 | 1 ± 0 | 0 ± 0 | 0.406 ± 0.019 | 0 ± 0 | 0.034 ± 0.0099 | -0.00929 ± 0.0023 |
| random | 3 | 2.51 ± 0.11 | 4.18 ± 0.22 | 0.448 ± 0.041 | 0.74 ± 0.021 | 0.277 ± 0.025 | 0.36 ± 0.015 | 0.249 ± 0.03 | 0.016 ± 0.005 | 1.72 ± 0.23 |

### V sweep (carry protocol, deterministic; U = utility, E = energy J, G = URLLC violation rate)

| V | SAGE carry U / E / G | SAGE reset U / E / G | Greedy (seed 42) U / E |
|---|---|---|---|
| 10 | 2.88 / 4.36 / 0.39 | 3.33 / 1.90 / 0.30 | 5.74 / 1.66 |
| 50 | 3.72 / 4.50 / 0.19 | 4.12 / 2.02 / 0.14 | 5.75 / 1.72 |
| 100 | 3.82 / 4.57 / 0.19 | 4.68 / 1.91 / 0.08 | 5.76 / 1.74 |
| 500 | 3.28 / 3.64 / 0.34 | 4.61 / 2.08 / 0.16 | 5.76 / 1.77 |
| 1000 | 3.95 / 3.18 / 0.20 | 4.61 / 2.25 / 0.10 | 5.77 / 1.79 |

## Phase 13 notes (ablation, `experiments/ablation.py`)

* **Setting:** headline SAGE-MAPPO configuration (queues reset each episode), 3 seeds (42-44), 10k training steps each, evaluated under the `reset` protocol on held-out scenarios. Switches live in `config.yaml` under `ablation:`.
  * **A** full method (the existing `main_reset_queues` runs, re-evaluated).
  * **B** `lyapunov_queues: false`: Q^E, Q^Delta held at zero (not in reward, not in observation; the evaluation policy masks the queue features).
  * **C** `primal_dual: false`: multipliers stay at zero, so r_SAGE = r_L.
  * **D** `projection: false`: the raw actor action is executed (training and evaluation).
  * **E** Independent PPO (`main` runs, re-evaluated).
* A and E were re-evaluated because the new metric `viol_resource` did not exist yet; results go to `eval_phase13.json` beside the original `eval.json`.
* **`viol_resource`** (new): fraction of slots whose EXECUTED action breaks a coupled capacity, association, fronthaul or domain constraint (MEC, power, bandwidth, AP association, fronthaul). The environment does not block such actions, it only reports them, so utility of an infeasible action is not a fair comparison; read D together with this column.
* **Findings (indicative: n=3, short training, wide CIs):**
  * **B (no queues):** energy about doubles (3.85 J vs 1.91 J) and the virtual queues grow (rate 1.39 vs 0.04 per slot), while utility does not drop. This is the clearest evidence for a contribution: the queues are what holds energy near budget.
  * **C (no multipliers):** within noise of A on every metric (and noisier). I could NOT show a benefit of the dual multipliers here; the constraint-satisfaction rates of both are similar and low.
  * **D (no projection):** utility is similar (4.74 vs 4.68), but 100% of slots execute resource-infeasible actions, and energy is higher (2.8 J). The apparent utility is obtained with resources that do not exist, so it is not a performance gain. This supports the projection as a necessary part of the method for feasibility.
  * **E (Independent PPO):** similar utility, much higher energy (4.45 J) and growing queues.
  * Sampled-mode results are in `results/ablation_tables.md`; figures `results/figures/abl_*.png`.

**protocol=reset, learned deterministic**

| method | n | mission_utility | energy_j | aoi_s | viol_urllc | viol_tracking | viol_semantic | viol_risk | viol_resource | constraint_satisfaction | queue_growth_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A: full SAGE-MAPPO | 3 | 4.68 ± 0.3 | 1.91 ± 0.9 | 0.138 ± 0.037 | 0.0853 ± 0.14 | 0.0707 ± 0.062 | 0.000413 ± 0.0011 | 0.000111 ± 0.00048 | 0 ± 0 | 0.404 ± 0.49 | 0.0394 ± 0.089 |
| B: no Lyapunov queues | 3 | 4.81 ± 0.29 | 3.85 ± 1.9 | 0.114 ± 0.052 | 0.0327 ± 0.029 | 0.0545 ± 0.027 | 0.0053 ± 0.016 | 0 ± 0 | 0 ± 0 | 0.634 ± 0.16 | 1.39 ± 1.8 |
| C: no dual multipliers | 3 | 4.48 ± 1.4 | 1.8 ± 1.2 | 0.2 ± 0.29 | 0.109 ± 0.28 | 0.0708 ± 0.089 | 0.0199 ± 0.076 | 0 ± 0 | 0 ± 0 | 0.364 ± 0.92 | 0.0223 ± 0.082 |
| D: no projection | 3 | 4.74 ± 1.4 | 2.8 ± 2.4 | 0.253 ± 0.7 | 0.0576 ± 0.14 | 0.0387 ± 0.072 | 0.0457 ± 0.19 | 0.0108 ± 0.046 | 1 ± 0 | 0.611 ± 0.49 | 0.706 ± 1.3 |
| E: Independent PPO | 3 | 4.88 ± 0.35 | 4.45 ± 0.42 | 0.712 ± 2.4 | 0.0742 ± 0.025 | 0.0744 ± 0.014 | 0.00366 ± 0.0084 | 0 ± 0 | 0 ± 0 | 0.591 ± 0.2 | 2.61 ± 2.9 |

## Layout

```
config/       YAML configuration (all tunable parameters)
environment/  SAGE-Split physical/mathematical model (Phase 1)
models/       Actor / critic networks (Phase 4)
algorithms/   Lyapunov, primal-dual, feasibility, PPO/MAPPO
baselines/    Greedy, Independent PPO, heuristic, random
training/     Training and run scripts
experiments/  Scalability, V sweep, convergence, ablation
evaluation/   Metrics and statistics
visualization/ Plots
utils/        Seeding, logging, checkpoints, config loading
tests/        pytest suite
```

Module files for later phases are created in the phase that implements them.

## Reproducibility

- Seeds are set with `utils.seed.set_seed`.
- Every run records its configuration and a `config_id` hash
  (`utils.config.load_config`).
- Training metrics are written to CSV (`utils.logger.CSVLogger`).
- Results go under `results/<algorithm>/<experiment>/<seed>/`.
