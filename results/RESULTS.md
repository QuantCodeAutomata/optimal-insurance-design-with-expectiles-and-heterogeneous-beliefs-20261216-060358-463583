# Results

Paper: Xia Han, Liyuan Lin, Jiacong Wang, *Optimal insurance design with expectiles and heterogeneous beliefs*, 2026 (arXiv:2612.23867).

All experiments are analytic or synthetic (closed-form partial moments, root finding, 1-D minimisation, and linear programs for the brute-force checks); no market data is used. The executed configuration is the paper configuration (`src/config.py`); the full run takes about 2 minutes (`./reproduce.sh`). Numbers come from the CSV files in `results/` saved by the final run.

Verdict rule: "reproduced" if within 10% of the paper's value with the same sign (structural claims: the claim holds); "partially reproduced" if the difference is not material (below 50%) but exceeds 10%; "not reproduced" otherwise.

## Numerical validation of the variational representation of expectiles (Proposition 2.1)
Laws: Exponential, Lognormal, Pareto, Gamma, two-point, Uniform, constant; 13 levels alpha in [0.01, 0.99]; 91 (law, alpha) pairs. Files: `exp1_pairs.csv`, `exp1_summary.csv`, `exp1_monte_carlo.csv`, `exp1_monotonicity.csv`, `exp1_variational.png`.

| Metric | Value | Paper's expected outcome | Verdict |
|---|---|---|---|
| max relative error, variational value vs balance-equation expectile | 1.68e-08 | < 1e-6 | reproduced |
| max abs error, value of the objective at d = Ex_alpha(X) vs expectile | 1.85e-14 | exact | reproduced |
| max residual of Eq. 2.5 / Eq. A.1 | 2.71e-14 / 1.85e-14 | exact identity | reproduced |
| infimum restricted to d >= 0 for X >= 0 | True | holds | reproduced |
| increasing in alpha; > E[X] for alpha > 1/2; < E[X] for alpha < 1/2; = E[X] at 1/2 | True | holds | reproduced |
| Monte Carlo (N = 1,000,000) expectile vs exact, max abs gap | 6.22e-03 | Monte Carlo precision | reproduced |

The largest argmin error (5.55e-08) is the optimiser resolution; the argmin is not unique for the constant law and at alpha = 1/2 (flat objective), where it is not compared.

## Classical expectile-based optimal insurance under the expected-value premium principle: stop-loss solution (Theorem 2.1)
Laws Exponential(1), Pareto(3,1), Uniform(0,5); alpha in {0.6, 0.7, 0.8, 0.9, 0.95, 0.99}; theta in {0, 0.2, 0.5, 1, 2, 4, 8, 12}: 144 cases (99 with beta > theta, 45 with beta <= theta). Files: `exp2_sweep.csv`, `exp2_bruteforce.csv`, `exp2_comparative_statics.csv`, `exp2_p_equals_q.csv`, `exp2_summary.csv`, `exp2_indemnity.png`.

| Metric | Value | Expected | Verdict |
|---|---|---|---|
| max gap, analytic (Eqs. 2.14-2.15) vs 2-D numerical minimisation of H1 v H2 | 7.80e-09 | equal | reproduced |
| analytic value <= numerical value in all cases | True | holds | reproduced |
| beta <= theta: no insurance optimal | True | holds | reproduced |
| brute-force LP over q(t) (1200 layers, 4 cases): max gap to analytic value | 1.40e-06 (all >= 0) | no retention beats the stop-loss | reproduced |
| LP retention is bang-bang and stop-loss shaped | True | holds | reproduced |
| Prop. 3.6 with P = Q recovers Theorem 2.1, max abs diff | 4.00e-15 | equal | reproduced |
| coverage increasing in alpha | True | holds | reproduced |

## Duet-expectile optimal insurance: layerwise threshold characterization and monotone survival-ratio cases (Theorem 3.1, Propositions 3.2-3.6)
Exponential pairs with lambda_P = 1 and lambda_Q in {1.2 (r decreasing), 0.5 (r increasing)}, a non-monotone-r mixture Q, and an M_Q > M_P case. Files: `exp3_duet_variational.csv`, `exp3_threshold_vs_lp.csv`, `exp3_monotone.csv`, `exp3_structures.csv`, `exp3_p_equals_q.csv`, `exp3_summary.csv`, `exp3_layers.png`.

| Metric | Value | Expected | Verdict |
|---|---|---|---|
| Prop. 3.2 variational value / argmin vs balance equation (20 cases with local dominance), max abs error | 4.27e-08 / 4.27e-08 | equal | reproduced |
| threshold rule (3.12) vs LP brute force, max abs diff in objective | 5.12e-09 | equal | reproduced |
| Props 3.5/3.6 vs general Prop. 3.4 (24 cases), max abs diff | 3.64e-06 | equal | reproduced |
| Props 3.5/3.6 vs direct duet-expectile evaluation of the contract | 3.33e-15 | equal | reproduced |
| Props 3.4-3.6 vs LP brute force, gap range | 1.83e-06 to 2.83e-06 (all >= 0) | no better contract | reproduced |
| P = Q reduces to Theorem 2.1 (psi = beta - theta), max abs diff | 8.88e-16 | equal | reproduced |
| non-monotone r: ceded layers | 2 separated layers, [0.197, 1.048) and [1.072, 22.09) | multi-layer structure possible | reproduced |
| M_Q > M_P: max q above M_P | 0 | layers above M_P fully ceded | reproduced |

## Numerical study of belief heterogeneity under a duet expectile with exponential losses (Section 5.1, Figures 3-6)
alpha = 0.9, theta = 0.4, lambda_P = 1. "Reported d" is the stop-loss attachment for lambda_Q <= lambda_P and d* of W_{d,m} for lambda_Q > lambda_P. Files: `exp4_baseline.csv`, `exp4_dominance.csv`, `exp4_fig3_table.csv`, `exp4_fig4a.csv`, `exp4_fig4b.csv`, `exp4_fig5a.csv`, `exp4_fig5b.csv`, `exp4_fig6a.csv`, `exp4_fig6b.csv`, `exp4_summary.csv`, `exp4_fig3.png`, `exp4_sweeps.png`.

| Metric | Ours | Paper | Verdict |
|---|---|---|---|
| Ex^{P,Q}(X), lambda_Q = 1.2 | 1.7472 | 1.7472 | reproduced |
| r(Ex^{P,Q}(X)), threshold 1/9 | 0.7051 | 0.7051 | reproduced |
| Fig. 3, lambda_Q = 1.2: (d, m) | (0.4645, 3.659) | (0.46, 3.66) | reproduced |
| Fig. 3, lambda_Q = 1: stop-loss d | 0.3987 | 0.40 | reproduced |
| Fig. 3, lambda_Q = 0.5: stop-loss d | 0.3815 | 0.38 | reproduced |
| Fig. 4(a) text endpoints (d, m) at lambda_Q = 1 / 2 | (0.388, 4.910) / (0.790, 1.457) | (0.39, 4.91) / (0.79, 1.46) | reproduced |
| Fig. 4(a) table, d (6 rows) | max abs diff 0.0445; 5 of 6 within 10% | table | partially reproduced |
| Fig. 4(a) table, m (6 rows) | max abs diff 0.4282; 5 of 6 within 10% | table | partially reproduced |
| Fig. 4(b) table, d (6 rows) | max abs diff 0.0004; 6 of 6 within 10% | 0.3815 ... 0.3987 | reproduced |
| Fig. 5, lambda_Q = 1.2: d (7 rows) | max abs diff 0.0181; 7 of 7 within 10% | table; text (1.04, 0.35) | reproduced |
| Fig. 5, lambda_Q = 1.2: m (7 rows) | max abs diff 0.2414; 6 of 7 within 10% | table; text (1.33, 6.10) | partially reproduced |
| Fig. 5, lambda_Q = 0.8: d (7 rows) | max abs diff 0.0091; 7 of 7 within 10% | table | reproduced |
| Fig. 6, lambda_Q = 1.2: d (6 rows) | max abs diff 0.0419; 3 of 6 within 10% | table; text (0.01, 0.56) | partially reproduced |
| Fig. 6, lambda_Q = 1.2: m (6 rows) | max abs diff 0.1391; 6 of 6 within 10% | table; text (8.42, 3.38) | reproduced |
| Fig. 6, lambda_Q = 0.8: d (6 rows) | max abs diff 0.0085; 6 of 6 within 10% | table | reproduced |
| Comparative statics: d up and m down in lambda_Q; d down and m up in alpha; d up and m down in theta | all hold | same | reproduced |

The text endpoints of the Fig. 5(a) and 6(a) sweeps are matched to rounding (ours: alpha = 0.7: (1.043, 1.327); alpha = 0.99: (0.351, 6.096); theta = 0.01: m = 8.416; theta = 0.5: (0.556, 3.382)). The Monte Carlo evaluation of the contracts (N = 1,000,000) differs from the analytic objective by at most 0.0027, and the contract perturbation test finds no nearby contract with a lower objective.

## Heterogeneous beliefs in premium pricing: general layerwise threshold characterization (Theorem 4.1, Proposition 4.1)
alpha = 0.9, theta = 0.4, P = Exp(1); five instances: Q = Exp(0.8), Exp(1.0), Exp(1.3), M_P < M_Q, M_P > M_Q. Files: `exp5_cases.csv`, `exp5_boundary.csv`, `exp5_q_equals_p.csv`, `exp5_summary.csv`, `exp5_retention.png`.

| Metric | Value | Expected | Verdict |
|---|---|---|---|
| Prop. 4.1 vs brute-force LP, max abs gap in objective (5 cases) | 6.99e-06; analytic never worse | equal | reproduced |
| G1 = G2 at the optimum | True | holds | reproduced |
| xi-index threshold rule agrees with the w-based rule | 1.00 | equal | reproduced |
| d0* in [d1, d2] and d2 >= Ex_alpha(X) | True / True | holds | reproduced |
| non-cheap premium | True | holds | reproduced |
| Remark 4.1: retained above M_P if M_P < M_Q; ceded above M_Q if M_P > M_Q | True | holds | reproduced |
| Q = P reduces to Theorem 2.1, abs value diff | 5.10e-07 | equal | reproduced |

## Distortion premium principles with heterogeneous beliefs: concave vs convex distortions and numerical illustrations (Propositions 4.2-4.3, Section 5.2, Figures 7-8)
S^P = e^(-t), alpha = 0.9, theta = 0.4. Files: `exp6_baseline.csv`, `exp6_cross_checks.csv`, `exp6_benchmark_thm21.csv`, `exp6_fig7_table.csv`, `exp6_fig8a.csv`, `exp6_fig8b.csv`, `exp6_summary.csv`, `exp6_fig7.png`, `exp6_fig8.png`.

| Metric | Ours | Paper | Verdict |
|---|---|---|---|
| concave g_ES (eta = 0.6): (d, m) | (1.6275, 2.3909) | (1.63, 2.39) | reproduced |
| convex g (gamma = 1.2): d | 0.3193 | 0.32 | reproduced |
| homogeneous benchmark d (gamma = 1) | 0.3987 | 0.40 | reproduced |
| non-cheapness for the three specifications | True | holds | reproduced |
| Fig. 8(a): d increasing, m decreasing in eta; eta = 0: (0.388, 4.910); eta = 0.7: (2.040, 2.040) | holds | (0.39, 4.91); (2.04, 2.04) | reproduced |
| Fig. 8(a) table (5 rows) | max abs diff d 0.040, m 0.253; 5 of 5 within 10% | table | reproduced |
| Fig. 8(b): d decreasing in gamma, 0.3987 to 0.2670 | max abs diff 0.0044 | 0.40 to 0.27 | reproduced |
| Fig. 7 retained-loss table (21 entries) | max abs diff 0.0135; 21 of 21 within 10% | table | reproduced |
| analytic vs brute force over (d, m), max abs gap | 3e-04 | equal up to grid | reproduced |
| Props 4.2/4.3 vs Prop. 4.1 solver, max abs value diff | 0.0 | equal | reproduced |

For eta = 0.7 and 0.8 the optimum has d = m = 2.040 = Ex_alpha(X), i.e. no insurance (`exp6_fig8a.csv`).

## Deviations from the paper
- Data source: the paper uses no market data and neither does this replication.
- Test laws, parameter grids, the non-monotone-r mixture Q, the bounded-support constructions and the Section 4 test instances are chosen here; the paper does not specify them for Sections 2-4 (the Section 5 parameters are the paper's).
- Interior entries of the paper's Figure 4(a), 5(a) and 6(a) tables differ from ours by up to 0.045 in d and 0.43 in m (rows marked partially reproduced), while the text endpoints of each sweep match to rounding. The paper does not state its solver or grid; the cause of the interior differences was not identified.
- The paper reports the homogeneous benchmark deductible as 0.36 (Fig. 4(a), 8(a)), 0.3987 (Fig. 4(b)) and 0.40 (text). Ours: 0.3878 with m = 4.910 (limited stop-loss form, as in the lambda_Q = 1 row of Fig. 4(a) and eta = 0 of Fig. 8(a)) and 0.3987 (stop-loss attachment, as in Fig. 4(b)); the optimal contract under the expected-value premium is not unique, and both attain the same objective, 1.3274.
- Monte Carlo cross-checks use N = 1,000,000 draws with seed 20261216; the paper specifies neither.

## Not reproduced
Nothing to report.
