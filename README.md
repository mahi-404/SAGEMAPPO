# SAGE-MAPPO

**Lyapunov-Guided Constrained Multi-Agent PPO for Sensing-Aided Generative Edge Split-Inference Orchestration in ISAC-Enabled Cell-Free Industry 5.0 Swarms**

[![CI](https://github.com/mahi-404/SAGEMAPPO/actions/workflows/ci.yml/badge.svg)](https://github.com/mahi-404/SAGEMAPPO/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/pytest-377%20passed-brightgreen.svg)](#running-tests)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](SAGE_MAPPO.pdf)

---

## Overview

This repository provides a complete, reproducible simulation and evaluation suite for **SAGE-MAPPO**, solving the **SAGE-Split** joint sensing, communication, computation, and generative-reconstruction orchestration problem for Autonomous Mobile Manipulator (AMM) swarms in an Industry 5.0 **cell-free massive MIMO + ISAC** network.

At each time slot, each AMM jointly selects:
- **Split inference point** (`s = 0` raw offload, `0 < s < L` split inference, `s = L` fully local)
- **Cell-free Access Point (AP) association** under fronthaul capacity limits
- **Continuous radio & compute allocations:** uplink communication power, ISAC sensing power, bandwidth split, local NPU frequency, MEC compute share, frame rate, semantic compression ratio, and generative reconstruction strength

### Key Components
| Component | Implementation | Role |
|---|---|---|
| **Lyapunov Drift-Plus-Penalty** | [`source_code/algorithms/lyapunov.py`](source_code/algorithms/lyapunov.py) | Virtual deficit queues for energy ($Q^E$) and Age-of-Information ($Q^\Delta$) |
| **Primal-Dual Multipliers** | [`source_code/algorithms/primal_dual.py`](source_code/algorithms/primal_dual.py) | Adaptive dual ascent for URLLC, kinematic tracking, semantic fidelity, and hallucination risk |
| **Hybrid-Action CTDE MAPPO** | [`source_code/algorithms/ppo.py`](source_code/algorithms/ppo.py), [`source_code/models/`](source_code/models/) | Shared decentralized actor (categorical, Bernoulli, squashed-Gaussian heads) + centralized critic |
| **Feasibility Projection ($\Pi_{\mathcal{F}}$)** | [`source_code/algorithms/feasibility.py`](source_code/algorithms/feasibility.py) | Enforces physical power, bandwidth, MEC, fronthaul, and nominal latency limits |
| **Baselines** | [`source_code/baselines/`](source_code/baselines/) | Lyapunov + Greedy, Independent PPO (IPPO), Rule-Based Heuristic, and Random Feasible |

---

## Benchmark & Ablation Highlights

Evaluated with **Common Random Numbers (CRN)** on held-out scenario seeds (`seed + 10000`, $n = 3$ training seeds, 95% Student-$t$ confidence intervals; see [`benchmark_results/main_tables.md`](benchmark_results/main_tables.md) and [`benchmark_results/ablation_tables.md`](benchmark_results/ablation_tables.md)):

### Main Comparison (`protocol=carry`, deterministic learned policies)

| Method | Mission Utility | Energy (J) `[Budget: 2.5 J]` | AoI (s) | Delivery Success | URLLC Violation | Constraint Sat. |
|---|---:|---:|---:|---:|---:|---:|
| **Lyapunov + Greedy** *(centralized upper benchmark)* | **5.80 ± 0.12** | **1.78 ± 0.07** | **0.053 ± 0.003** | **100%** | **0.000** | **99.9%** |
| **SAGE-MAPPO (reset queues)** | 4.68 ± 0.31 | 1.91 ± 0.90 | 0.136 ± 0.031 | 94.0% | 0.083 | 39.9% |
| **Independent PPO (IPPO)** | 4.72 ± 0.41 | 4.38 ± 0.21 *(violates budget)* | 2.53 ± 10.0 | 90.4% | 0.107 | 50.5% |
| **Rule-Based Heuristic** | 3.23 ± 0.10 | 1.97 ± 0.002 | 0.078 ± 0.0001 | 100% | 0.000 | 3.4% |
| **Random Feasible** | 2.51 ± 0.11 | 4.18 ± 0.22 | 0.448 ± 0.041 | 74.0% | 0.277 | 1.6% |

> **Note:** With $n = 3$ seeds and short 10k-step training runs, confidence intervals for SAGE-MAPPO vs. IPPO overlap on mission utility and AoI; the statistically non-overlapping advantage of SAGE-MAPPO (reset) is energy budget compliance (**1.91 ± 0.90 J** vs. **4.38 ± 0.21 J**). Removing Lyapunov queues raises energy to **3.85 ± 1.90 J**, and removing $\Pi_{\mathcal{F}}$ causes **100% resource constraint violations** (`viol_resource = 1.0`).

---

## Visual Results

<p align="center">
  <img src="14_Evaluation_Graphs/01_Mission_Utility.png" width="48%" alt="Mission Utility" />
  <img src="14_Evaluation_Graphs/02_Energy_Consumption.png" width="48%" alt="Energy Consumption" />
</p>
<p align="center">
  <img src="14_Evaluation_Graphs/03_Age_of_Information_AoI.png" width="48%" alt="Age of Information" />
  <img src="14_Evaluation_Graphs/13_Tradeoff_Parameter_V_Sweep.png" width="48%" alt="Trade-off Parameter V Sweep" />
</p>

All 14 comparison plots are available in [`14_Evaluation_Graphs/`](14_Evaluation_Graphs/) (open [`14_Evaluation_Graphs/view_graphs.html`](14_Evaluation_Graphs/view_graphs.html) locally for an annotated gallery).

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml              # Automated pytest CI workflow
├── 14_Evaluation_Graphs/                 # 14 evaluation PNGs, README.txt, view_graphs.html
├── ALL_results/                          # Saved checkpoints, training logs, and sweep artifacts
├── benchmark_results/                    # main_tables.md and ablation_tables.md
├── source_code/                          # Core Python implementation
│   ├── algorithms/                       # Lyapunov, primal-dual, feasibility, PPO, buffer
│   ├── baselines/                        # Lyapunov+Greedy, IPPO, Heuristic, Random, runner
│   ├── config/config.yaml                # System, physics, and training hyperparameters
│   ├── environment/                      # SAGE-Split Gym-style environment & channel/physics models
│   ├── evaluation/                       # Metrics, evaluators, and statistical summaries
│   ├── models/                           # HybridActor, CentralizedCritic, RunningNormalizer
│   ├── tests/                            # Unit & integration test suites
│   ├── training/                         # Training & baseline CLI entrypoints
│   ├── utils/                            # Seeding, logging, config loader, checkpoints
│   ├── visualization/                    # Plotting utilities and figure regeneration
│   ├── README.md                         # Detailed phase-by-phase engineering & modelling notes
│   └── requirements.txt                  # Python dependencies
├── EXECUTION_AND_REPRODUCIBILITY_GUIDE.md
├── Google_Deep_Review_Rounds_Report.md   # 3-round peer review & revision log (plus .docx)
├── Overleaf_Source.zip                   # LaTeX source archive
├── SAGE_MAPPO.pdf                        # Compiled paper
└── CITATION.cff                          # Repository citation metadata
```

---

## Quickstart

### 1. Environment Setup (Python 3.11+)

```bash
cd source_code
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Running Algorithms & Baselines

All commands run from `source_code/`:

```bash
# Proposed SAGE-MAPPO
python -m training.train_sage_mappo --iterations 2 --out results/sage_mappo_run

# Baselines
python -m training.run_greedy --episodes 1
python -m training.run_heuristic --episodes 2
python -m training.train_independent_ppo --episodes 5 --out results/ippo_run
python -m training.run_random --episodes 2

# Regenerate evaluation plots from saved results
python -m visualization.plot_all_results
```

For full multi-seed evaluation instructions and parameter disclosures, see [`EXECUTION_AND_REPRODUCIBILITY_GUIDE.md`](EXECUTION_AND_REPRODUCIBILITY_GUIDE.md) and [`source_code/README.md`](source_code/README.md).

---

## Running Tests

From `source_code/`:

```bash
pytest -q --ignore=tests/test_ablation.py --ignore=tests/test_experiments.py
```

- **Verified status:** `377 passed` across 16 test suites covering environment physics, Lyapunov queues, primal-dual updates, feasibility projection, actor/critic networks, PPO/MAPPO, evaluation metrics, and all baselines.
- *(Note: `tests/test_ablation.py` and `tests/test_experiments.py` reference an `experiments` package not included in this archive, so they are excluded above.)*

---

## Documentation & Artifacts

- **Paper:** [`SAGE_MAPPO.pdf`](SAGE_MAPPO.pdf) (LaTeX source in [`Overleaf_Source.zip`](Overleaf_Source.zip))
- **Technical Notes:** [`source_code/README.md`](source_code/README.md)
- **Reproducibility Guide:** [`EXECUTION_AND_REPRODUCIBILITY_GUIDE.md`](EXECUTION_AND_REPRODUCIBILITY_GUIDE.md)
- **Review History:** [`Google_Deep_Review_Rounds_Report.md`](Google_Deep_Review_Rounds_Report.md)

---

## Team & Attribution

- **Authors:** Sai Basitha, Pati Sarupya, Nandini, Glory K, Mahitha
- **Supervisor:** Dr. Jagadeesha R B
- Foundational formulation adopted from *SAGE-Split: Sensing-Aided Generative Edge Split-Inference Orchestration for ISAC-Enabled Cell-Free Industry 5.0 Autonomous Mobile Manipulator Swarms*. See [`CITATION.cff`](CITATION.cff) for citation metadata.
