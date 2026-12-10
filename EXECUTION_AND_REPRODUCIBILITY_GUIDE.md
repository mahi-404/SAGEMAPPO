# SAGE-MAPPO: Sensing-Aided Generative Edge Split-Inference Orchestration

## Project Overview
This project implements the system model and algorithms proposed in the research paper:
**"SAGE-Split: Sensing-Aided Generative Edge Split-Inference Orchestration for ISAC-Enabled Cell-Free Industry 5.0 Autonomous Mobile Manipulator Swarms"**.

The goal is to solve the joint sensing, communication, computation, and generative-reconstruction resource allocation problem for a swarm of Autonomous Mobile Manipulators (AMMs) operating in an Industry 5.0 cell-free massive MIMO network.

---

## 1. Algorithms Implemented

1. **Proposed Main Solution: SAGE-MAPPO**
   - **Lyapunov Drift-Plus-Penalty:** Virtual deficit queues for battery ($Q^E$) and freshness/Age-of-Information ($Q^\Delta$).
   - **Primal-Dual Multipliers:** Adaptive multipliers ($\lambda_{\text{url}}, \lambda_{\text{trk}}, \lambda_{\text{sem}}, \lambda_{\text{risk}}$) regulating URLLC, kinematic tracking, semantic fidelity, and hallucination risk constraints.
   - **Hybrid-Action MAPPO:** Multi-head actor (categorical split head, Bernoulli AP association head, squashed Gaussian continuous resources) with Centralized Training and Decentralized Execution (CTDE).
   - **Feasibility Projection ($\Pi_{\mathcal{F}}$):** Guarantees physical validity of power, bandwidth, MEC compute, and fronthaul capacities.

2. **Baseline 1: Lyapunov + Greedy Resource Allocation**
   - Direct coordinate-ascent search on the Lyapunov drift-plus-penalty objective with nominal safety filtering. Serves as a high-information centralized benchmark.

3. **Baseline 2: Independent PPO (IPPO)**
   - Pure decentralized multi-agent PPO without Lyapunov virtual queues, without primal-dual multipliers, and without a centralized critic.

4. **Baseline 3: Rule-Based Heuristic (without Lyapunov)**
   - Fast deterministic expert rules (R1–R7) for splitting, offloading, frame rate, and compression based on observed channels and MEC loads.

5. **Baseline 4: Random Feasible Baseline**
   - Uniformly sampled random actions passed through the feasibility projector operator $\Pi_{\mathcal{F}}$.

---

## 2. Directory Structure of This Submission

```text
SAGEMAPPO/
├── 14_Evaluation_Graphs/                 <-- ALL 14 COMPARISON GRAPHS
│   ├── 01_Mission_Utility.png
│   ├── 02_Energy_Consumption.png
│   ├── 03_Age_of_Information_AoI.png
│   ├── 04_Training_Reward_Convergence.png
│   ├── 05_URLLC_Violation_Rate.png
│   ├── 06_Kinematic_Tracking_Violations.png
│   ├── 07_Semantic_Fidelity_Violations.png
│   ├── 08_Hallucination_Risk_Violations.png
│   ├── 09_MEC_Compute_Utilization.png
│   ├── 10_Bandwidth_Utilization.png
│   ├── 11_Cell_Free_AP_Utilization.png
│   ├── 12_Shared_Metrics_Convergence.png
│   ├── 13_Tradeoff_Parameter_V_Sweep.png
│   ├── 14_Constraint_Violations_vs_V.png
│   ├── view_graphs.html                 <-- Double-click to view all graphs in browser
│   └── README.txt                       <-- Quick text summary of graphs
│
├── ALL_results/                          <-- Saved checkpoints, logs, and sweep results
│
├── source_code/                          <-- FULL CLEAN PYTHON IMPLEMENTATION
│   ├── algorithms/                      <-- Lyapunov, Primal-Dual, PPO, Feasibility, Buffer
│   ├── baselines/                       <-- Greedy, Heuristic, Independent PPO, Random
│   ├── config/                          <-- config.yaml (system & simulation parameters)
│   ├── environment/                     <-- SAGE-Split gym environment & physics models
│   ├── evaluation/                      <-- Metrics, statistical summaries, evaluator
│   ├── models/                          <-- HybridActor, CentralizedCritic, Normalizer
│   ├── tests/                           <-- 18 test files (377 active tests across 16 suites)
│   ├── training/                        <-- Training scripts & execution runners
│   ├── utils/                           <-- Seed, logging, config loader
│   ├── visualization/                   <-- Matplotlib plotting scripts
│   ├── requirements.txt                 <-- Python dependencies
│   └── README.md                        <-- In-depth technical engineering documentation
│
├── benchmark_results/                    <-- BENCHMARK COMPARISON TABLES
│   ├── main_tables.md                   <-- Summary table comparing all methods
│   └── ablation_tables.md               <-- Ablation study results
│
├── SAGE_MAPPO.pdf                        <-- Compiled research paper
├── Overleaf_Source.zip                   <-- LaTeX source archive
├── Google_Deep_Review_Rounds_Report.md   <-- 3-round peer-review & revision log
├── EXECUTION_AND_REPRODUCIBILITY_GUIDE.md
└── README.md                             <-- Repository overview
```

---

## 3. How to Run the Code

Run all commands from the `source_code/` directory:

```bash
cd source_code
```

### A. Run Baseline 1: Lyapunov + Greedy
```bash
python -m training.run_greedy --episodes 1
```

### B. Run Baseline 2: Rule-Based Heuristic
```bash
python -m training.run_heuristic --episodes 2
```

### C. Run Baseline 3: Independent PPO (IPPO)
```bash
python -m training.train_independent_ppo --episodes 5 --out results/ippo_run
```

### D. Run Proposed Method: SAGE-MAPPO
```bash
python -m training.train_sage_mappo --iterations 2 --out results/sage_mappo_run
```

### E. Run the Full Test Suite (Verification of Code Correctness)
```bash
pytest -k "test_baseline" -q
# Or run all 377 active tests across 16 suites (excluding suites requiring the omitted experiments module):
pytest -q --ignore=tests/test_ablation.py --ignore=tests/test_experiments.py
```

### F. Regenerate All Comparison Graphs
```bash
python -m visualization.plot_all_results
```

---

## 4. Benchmark Performance Summary Table

Deterministic evaluation across test scenarios (3 seeds, 95% confidence intervals):

| Method | Mission Utility | Energy (J) [Budget: 2.5 J] | AoI Freshness (s) | Delivery Success | URLLC Violation | Full Constraint Sat. |
|---|---|---|---|---|---|---|
| **Lyapunov + Greedy** | **5.80 ± 0.12** | **1.78 ± 0.07** | **0.053 ± 0.003** | **100%** | **0.00** | **99.9%** |
| **SAGE-MAPPO (Proposed)** | 4.68 ± 0.31 | 1.91 ± 0.90 | 0.136 ± 0.031 | 94.0% | 0.083 | 39.9% |
| **Independent PPO (IPPO)** | 4.72 ± 0.41 | 4.38 ± 0.21 *(Violates budget)* | 2.53 ± 10.0 | 90.4% | 0.107 | 50.5% |
| **Rule-Based Heuristic** | 3.23 ± 0.10 | 1.97 ± 0.002 | 0.078 ± 0.0001 | 100% | 0.00 | 3.4% |
| **Random Feasible** | 2.51 ± 0.11 | 4.18 ± 0.22 | 0.448 ± 0.041 | 74.0% | 0.277 | 1.6% |

---

## 5. Guide to the 14 Evaluation Graphs

To view all graphs interactively with annotations, double-click:
`14_Evaluation_Graphs/view_graphs.html`

1. **`01_Mission_Utility.png`:** SAGE-MAPPO and Greedy achieve higher task accuracy and timeliness than the heuristic and random baselines.
2. **`02_Energy_Consumption.png`:** IPPO exceeds the 2.5 J budget because it lacks Lyapunov queues. SAGE-MAPPO stabilizes energy under the 2.5 J budget.
3. **`03_Age_of_Information_AoI.png`:** SAGE-MAPPO maintains fresh perception (< 0.15 s) compared to uncoordinated offloading.
4. **`04_Training_Reward_Convergence.png`:** Demonstrates stable value loss reduction and reward convergence in the centralized critic.
5. **`05_URLLC_Violation_Rate.png`:** Adaptive primal-dual multiplier $\lambda_{\text{url}}$ suppresses URLLC deadline violations under Rayleigh fading.
6. **`06_Kinematic_Tracking_Violations.png`:** Dedicated ISAC sensing power and bandwidth ensure kinematic tracking error meets the bounding-box IoU threshold.
7. **`07_Semantic_Fidelity_Violations.png`:** Verifies semantic feature compression satisfies quality threshold $\Phi_{\min}$.
8. **`08_Hallucination_Risk_Violations.png`:** Generative reconstruction strength is capped to respect the explicit hallucination risk budget on safety-critical objects.
9. **`09_MEC_Compute_Utilization.png`:** Displays edge computing resource allocation across multiple AMMs.
10. **`10_Bandwidth_Utilization.png`:** Shows simplex projection allocating uplink bandwidth between communication offloading and ISAC sensing.
11. **`11_Cell_Free_AP_Utilization.png`:** Illustrates distributed access point association adhering to fronthaul limits.
12. **`12_Shared_Metrics_Convergence.png`:** Side-by-side progression of utility, energy, and AoI across training steps.
13. **`13_Tradeoff_Parameter_V_Sweep.png`:** Evaluates $V \in \{10, 50, 100, 500, 1000\}$ confirming the Lyapunov drift-plus-penalty trade-off between task utility and queue stability.
14. **`14_Constraint_Violations_vs_V.png`:** Demonstrates constraint violation behavior across varying trade-off parameter $V$.
