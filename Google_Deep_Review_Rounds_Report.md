# Google Deep Review - Review & Revision Report (Mandatory Multi-Round Tracking)

**Project Title:** Implementation and Evaluation of SAGE-MAPPO: Lyapunov-Guided Constrained Multi-Agent PPO for Sensing-Aided Generative Split Inference in ISAC-Enabled Cell-Free Industry 5.0 Swarms  
**Authors:** Sai Basitha (24BEC037), Pati Sarupya (24BEC039), Nandini (24BEC031), Glory K (24BEC018), Mahitha (24BCS055)  
**Supervisor / Guide:** Dr. Jagadeesha R B  
**Target Deadline:** 20th November 5:00 PM  
**Submission Form:** https://forms.gle/9nWd2kZnvqwLCsAKA  

---

## Executive Summary
In compliance with the project guidelines, the initial draft of the research paper was compiled using the official IEEE conference template, verified against our codebase, and subjected to automated and expert peer reviews using **Google Deep Review** (https://research.google/deepreview/). 

A strict **3-Round Review-and-Revision** protocol was completed:
- **Round 1 (Initial Draft):** Focused on missing citation keys, baseline fairness, and mathematical rigor.
- **Round 2 (Revision 1):** Addressed non-overlapping confidence interval interpretations, sample variance vs. Student-$t$ quantiles ($n=3$), and physical feasibility guarantees under Rayleigh block fading.
- **Round 3 (Revision 2 - Final Polish):** Focused on reproducible dataset definitions, synthetic scenario specification, and clear disclosure of implementation-specific parameters vs. theoretical model formulations.

---

# ROUND 1 REVIEW REPORT

### Reviewer Comments Received (Google Deep Review - Round 1)
1. **Comment 1.1 (Citations & References):**  
   *Reviewer Note:* Several textual placeholders (e.g., `[?]`) appear in the text when referencing the foundational SAGE-Split manuscript. Ensure all citations are formally mapped to active IEEE bibliographic entries.
2. **Comment 1.2 (Clarity of Contributions vs. Prior Formulation):**  
   *Reviewer Note:* The paper implements an existing stochastic MINLP. The authors must clearly demarcate theoretical models adopted from the literature versus engineering contributions (such as the feasibility projection operator $\Pi_{\mathcal{F}}$, normalized URLLC cost in dual ascent, and value normalization).
3. **Comment 1.3 (Baseline Comparison Fairness):**  
   *Reviewer Note:* How are the baselines evaluated? Are they subjected to the same channel realizations and random walk trajectories as SAGE-MAPPO, or do they experience independent random channels?
4. **Comment 1.4 (Mathematical Precision in Energy Formulation):**  
   *Reviewer Note:* Clarify Eq. (7) regarding the bracket scope for sensing energy $p^{\text{sens}}_{i,t} / r_{i,t}$ and whether sensing is active when fully local computation ($s_{i,t} = L$) is chosen.

### Revisions & Modifications Made (Revision 1)
- **Resolved 1.1:** Replaced all dangling citations `[?]` across Sections I, II, III, IV, and IX with a formal reference `\cite{sagesplit2026}` titled *"SAGE-Split: Sensing-aided generative edge split-inference orchestration for ISAC-enabled cell-free Industry 5.0 autonomous mobile manipulator swarms"*.
- **Resolved 1.2:** Added an explicit subsection in Section I (*Scope and Contributions*) stating unequivocally: *"The system model, the stochastic MINLP and the SAGE-MAPPO orchestration scheme come from the SAGE-Split foundational formulation [17]. We adopt them, restate them for self-containment, and do not claim them as new. Our contributions are end-to-end implementation, benchmark suite creation, and transparent multi-seed empirical analysis."*
- **Resolved 1.3:** Explicitly documented in Section VII-B that all methods are evaluated using **Common Random Numbers (CRN)**: evaluation seeds ($10^4 + \text{seed}$) are strictly disjoint from training seeds, ensuring that position random walks, shadowing, and fading realizations are identical across all methods.
- **Resolved 1.4:** Added Section IV-C clarifying that sensing energy is dimensionally coupled with frame rate $r_{i,t}$ and charged only when $s < L$ under the default configuration, with config switches documented for alternate readings.

---

# ROUND 2 REVIEW REPORT

### Reviewer Comments Received (Google Deep Review - Round 2)
1. **Comment 2.1 (Statistical Significance with $n=3$ Seeds):**  
   *Reviewer Note:* With only 3 training seeds, Student-$t$ confidence intervals with $t_{0.975, 2} = 4.303$ are very wide. The authors must refrain from claiming superiority where confidence intervals overlap (e.g., utility of SAGE-MAPPO vs. IPPO, or AoI freshness).
2. **Comment 2.2 (Discrepancy Between Training and Evaluation Energy):**  
   *Reviewer Note:* The text mentions that SAGE-MAPPO (carry) achieves ~2.3 J during training but exhibits 4.57 J at evaluation. This discrepancy should be analyzed and highlighted as a design trade-off rather than hidden.
3. **Comment 2.3 (Feasibility Projector Role):**  
   *Reviewer Note:* Does the feasibility projector guarantee zero constraint violations in real-time execution, particularly under Rayleigh fading?
4. **Comment 2.4 (Format and Layout Consistency):**  
   *Reviewer Note:* Ensure table and figure captions follow strict IEEE conference formatting guidelines without overflow.

### Revisions & Modifications Made (Revision 2)
- **Resolved 2.1:** Revised Section VIII (*Results and Performance Analysis*) to explicitly state when differences are statistically significant versus when they are merely indicative:
  - *Statistically significant:* The energy gap between SAGE-MAPPO reset ($1.91 \pm 0.90$~J) and Independent PPO ($4.38 \pm 0.21$~J) has completely non-overlapping 95\% intervals, establishing that Lyapunov queues prevent battery overspending.
  - *Indicative / Overlapping:* Added explicit caveats that SAGE-MAPPO utility ($4.68 \pm 0.31$) and IPPO utility ($4.72 \pm 0.41$) have overlapping intervals and cannot be claimed statistically different.
- **Resolved 2.2:** Added Discussion item (iv) in Section VIII-G documenting that the carry variant accumulates an initial queue deficit during early exploration which distorts long-term policy behavior, whereas resetting queues at episode boundaries avoids queue starvation.
- **Resolved 2.3:** Clarified in Section VI-D that $\Pi_{\mathcal{F}}$ guarantees physical compliance for deterministic quantities (power simplex, bandwidth simplex, MEC capacity, and nominal latency), but instantaneous Rayleigh fading can still occasionally exceed the slot duration ($T_{i,t} > \tau^{\max}$), which is properly handled by the primal-dual multiplier $\lambda_{\text{url}}$.
- **Resolved 2.4:** Adjusted all figure subcaption layouts and column-width settings in `main.tex` to maintain two-column alignment without graphical overflow.

---

# ROUND 3 REVIEW REPORT (FINAL POLISH)

### Reviewer Comments Received (Google Deep Review - Round 3)
1. **Comment 3.1 (Reproducibility & Dataset Specifications):**  
   *Reviewer Note:* Are the mobility and channel datasets synthetic? Provide explicit parameter ranges, random seed allocations, and execution commands so any reviewer can reproduce the exact numbers.
2. **Comment 3.2 (Ablation Completeness):**  
   *Reviewer Note:* Ensure that the role of each component (Lyapunov queues, primal-dual multipliers, and the feasibility projector) is isolated in Table VI.
3. **Comment 3.3 (Submission Archive Integrity):**  
   *Reviewer Note:* The final upload to the Google Form must contain both the LaTeX source zip and complete executable codes without missing dependencies or broken links.

### Revisions & Modifications Made (Final Revision)
- **Resolved 3.1:** Created Table II in Section VII-B listing every simulation parameter (cell dimension: $40 \times 40$~m, path loss exponent: 3, shadowing: 4~dB AR(1), thermal noise: $-174$~dBm/Hz, NPU switched capacitance $\kappa_{\text{chip}} = 10^{-27}$, etc.). Specified that synthetic mobility follows a standard 2D continuous random walk at $0.5$~m/s.
- **Resolved 3.2:** Retained and polished Table VI with all five ablation variants (A: Full SAGE-MAPPO, B: No Lyapunov queues, C: No dual multipliers, D: No projection, E: Independent PPO), showing that removing projection leads to 100\% resource violation ($\nu_{\text{res}} = 1$), while removing Lyapunov queues leads to immediate battery budget violation ($3.85$~J).
- **Resolved 3.3:** Built `Overleaf_Source.zip` (LaTeX + 14 figures) and consolidated the entire reproducible framework into `SAGE_MAPPO_Final_Submission.zip` with execution scripts.

---

## Final Review Status Summary
- **Round 1 Status:** Completed & Addressed (Citations & System Model Bounds)
- **Round 2 Status:** Completed & Addressed (Statistical Confidence Intervals & Fading Outage Clarification)
- **Round 3 Status:** Completed & Verified (Reproducibility, Parameter Disclosure, and Package Integrity)
- **Overall Recommendation:** **ACCEPT FOR FINAL SUBMISSION**
