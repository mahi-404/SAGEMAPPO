SAGE-MAPPO PROJECT: 14 KEY EVALUATION GRAPHS
==================================================

01_Mission_Utility.png
  Title: Mission Utility
  What it proves: SAGE-MAPPO and Greedy achieve higher task accuracy and timeliness than the heuristic and random baselines.
  Source file: g01_mission_utility_carry_deterministic.png
----------------------------------------
02_Energy_Consumption.png
  Title: Energy Consumption (J / slot)
  What it proves: IPPO exceeds the 2.5 J budget because it lacks Lyapunov queues. SAGE-MAPPO stabilizes energy under the 2.5 J budget.
  Source file: g02_energy_carry_deterministic.png
----------------------------------------
03_Age_of_Information_AoI.png
  Title: Age-of-Information (Freshness)
  What it proves: SAGE-MAPPO keeps perception fresh (< 0.15 s) compared to random offloading.
  Source file: g03_aoi_carry_deterministic.png
----------------------------------------
04_Training_Reward_Convergence.png
  Title: Training Convergence
  What it proves: Centralized critic loss drops and Lyapunov reward converges cleanly over training steps.
  Source file: g04_reward_sage.png
----------------------------------------
05_URLLC_Violation_Rate.png
  Title: URLLC Violation Rate
  What it proves: Primal-dual multiplier lambda_url drives URLLC deadline violations close to zero.
  Source file: g05_viol_urllc_carry_deterministic.png
----------------------------------------
06_Kinematic_Tracking_Violations.png
  Title: Kinematic Tracking Violations
  What it proves: ISAC sensing velocity estimates keep IoU above tracking threshold delta_th.
  Source file: g06_viol_tracking_carry_deterministic.png
----------------------------------------
07_Semantic_Fidelity_Violations.png
  Title: Semantic Fidelity Violations
  What it proves: Feature compression is kept above semantic threshold Phi_min.
  Source file: g07_viol_semantic_carry_deterministic.png
----------------------------------------
08_Hallucination_Risk_Violations.png
  Title: Hallucination Risk Violations
  What it proves: Generative reconstruction never exceeds the safety risk budget on critical objects.
  Source file: g08_viol_risk_carry_deterministic.png
----------------------------------------
09_MEC_Compute_Utilization.png
  Title: MEC Compute Utilization
  What it proves: Demonstrates how the MEC server compute capacity is shared among AMMs.
  Source file: g09_mec_util_carry_deterministic.png
----------------------------------------
10_Bandwidth_Utilization.png
  Title: Bandwidth Utilization
  What it proves: Shows the simplex projection sharing uplink bandwidth between comm and sensing.
  Source file: g10_bw_util_carry_deterministic.png
----------------------------------------
11_Cell_Free_AP_Utilization.png
  Title: Cell-Free AP Utilization
  What it proves: Shows soft association of AMMs to distributed access points without fronthaul overflow.
  Source file: g11_ap_util_carry_deterministic.png
----------------------------------------
12_Shared_Metrics_Convergence.png
  Title: Convergence Across Methods
  What it proves: Side-by-side progression of utility, energy, and AoI across training steps.
  Source file: g12_conv_utility.png
----------------------------------------
13_Tradeoff_Parameter_V_Sweep.png
  Title: Trade-off Parameter V Sweep
  What it proves: Explores V in {10, 50, 100, 500, 1000} to prove the Lyapunov utility-vs-queue trade-off.
  Source file: g13_utility_vs_V.png
----------------------------------------
14_Constraint_Violations_vs_V.png
  Title: Constraint Violations vs V
  What it proves: Demonstrates stability of safety violations as V is tuned.
  Source file: g14_viol_urllc_vs_V.png
----------------------------------------