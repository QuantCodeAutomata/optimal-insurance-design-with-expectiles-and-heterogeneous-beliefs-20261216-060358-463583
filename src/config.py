"""All experiment parameters (module-level constants) and the paper's reported reference values."""

# ---------------------------------------------------------------- general
SEED = 20261216  # random seed for Monte Carlo draws; not specified in the paper
RESULTS_DIR = "results"  # output directory for tables and figures

# ---------------------------------------------------------------- exp_1: variational representation (Prop. 2.1)
EXP1_ALPHAS = [0.01, 0.1, 0.2, 0.3, 0.4, 0.49, 0.5, 0.51, 0.6, 0.7, 0.8, 0.9, 0.99]  # expectile levels; not specified in the paper
EXP1_MC_SAMPLES_PAPER = 1_000_000  # Monte Carlo sample size N for the empirical-law check; not specified in the paper
EXP1_MC_SAMPLES_RUN = 1_000_000  # executed Monte Carlo sample size
EXP1_TOL_REL = 1e-6  # relative tolerance for exact-moment identities; not specified in the paper
EXP1_GRID_POINTS = 4001  # grid size for the scan of d before local refinement; not specified in the paper
EXP1_LAWS = {  # test laws: name -> (class name, constructor arguments); not specified in the paper
    "Exponential(1.5)": ("Exponential", (1.5,)),
    "Lognormal(0,0.8)": ("Lognormal", (0.0, 0.8)),
    "Pareto(3,1)": ("Pareto", (3.0, 1.0)),
    "Gamma(2,1)": ("Gamma", (2.0, 1.0)),
    "TwoPoint(1|5; .7|.3)": ("Discrete", ([1.0, 5.0], [0.7, 0.3])),
    "Uniform(0,3)": ("Uniform", (3.0,)),
    "Constant(2)": ("Constant", (2.0,)),
}

# ---------------------------------------------------------------- exp_2: classical stop-loss (Thm. 2.1)
EXP2_ALPHAS = [0.6, 0.7, 0.8, 0.9, 0.95, 0.99]  # expectile levels alpha in (1/2,1); not specified in the paper
EXP2_THETAS = [0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]  # safety loadings spanning theta < beta and theta >= beta
EXP2_LAWS = {  # name -> (class name, constructor arguments); not specified in the paper
    "Exponential(1)": ("Exponential", (1.0,)),
    "Pareto(3,1)": ("Pareto", (3.0, 1.0)),
    "Uniform(0,5)": ("Uniform", (5.0,)),
}
EXP2_NUMERIC_D_POINTS = 200  # scan points of d in the two-dimensional numerical minimisation; not specified in the paper
EXP2_BF_CELLS = 1200  # layers of the brute-force LP grid; not specified in the paper
EXP2_BF_D0_POINTS = 60  # scan points for the layer index d0 in the brute-force search
EXP2_BF_CASES = [("Exponential(1)", 0.9, 0.4), ("Exponential(1)", 0.8, 0.2), ("Pareto(3,1)", 0.9, 0.4), ("Uniform(0,5)", 0.9, 0.4)]
EXP2_BF_SHAPE_TOL = 0.05  # tolerated survival-weighted L1 distance (relative to E[X]) between the LP retention and U_m*; discretisation-induced, not in the paper
EXP2_BF_TOL = 2e-3  # tolerated (grid-induced) gap between brute-force and analytic objective

# ---------------------------------------------------------------- exp_3: duet-expectile layer structure (Thm. 3.1, Props. 3.2-3.6)
EXP3_ALPHA = 0.9  # duet expectile level; Sec. 5.1
EXP3_THETA = 0.4  # safety loading; Sec. 5.1
EXP3_LAMBDA_P = 1.0  # exponential rate under P; Sec. 5.1
EXP3_LAMBDA_Q_DECREASING_R = 1.2  # Q lighter than P: r decreasing; Sec. 5.1
EXP3_LAMBDA_Q_INCREASING_R = 0.5  # Q heavier than P: r increasing; Sec. 5.1
EXP3_GRID_N = 3000  # cells of the layer grid for engine runs
EXP3_BF_CELLS = 900  # cells of the LP brute-force grid
EXP3_MIX_WEIGHT_LIGHT = 0.9  # weight of the light exponential component of the non-monotone Q (construction not given in the paper)
EXP3_MIX_RATE_HEAVY = 0.4  # rate of the heavy exponential component of Q (not given in the paper)
EXP3_MIX_RATE_LIGHT = 4.0  # rate of the light exponential component of Q (not given in the paper)
EXP3_BOUNDED_MP = 4.0  # essential supremum M_P of the loss under P in the M_Q > M_P test (not given in the paper)

# ---------------------------------------------------------------- exp_4: exponential losses under a duet expectile (Sec. 5.1, Figs. 3-6)
EXP4_ALPHA = 0.9  # duet expectile level; Sec. 5.1
EXP4_THETA = 0.4  # safety loading; Sec. 5.1
EXP4_LAMBDA_P = 1.0  # exponential rate under P; Sec. 5.1
EXP4_LAMBDA_Q_FIG3 = [1.2, 1.0, 0.5]  # Q rates of Figure 3
EXP4_FIG3_X = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]  # loss levels of the Figure 3 table
EXP4_LAMBDA_Q_FIG4A = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]  # Figure 4(a)
EXP4_LAMBDA_Q_FIG4B = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # Figure 4(b)
EXP4_ALPHAS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99]  # Figure 5
EXP4_LAMBDA_Q_FIG5A = 1.2  # Figure 5(a)
EXP4_LAMBDA_Q_FIG5B = 0.8  # Figure 5(b)
EXP4_THETAS_FIG6A = [0.01, 0.10, 0.20, 0.30, 0.40, 0.50]  # Figure 6(a)
EXP4_THETAS_FIG6B = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]  # Figure 6(b)
EXP4_LAMBDA_Q_FIG6A = 1.2  # Figure 6(a)
EXP4_LAMBDA_Q_FIG6B = 0.8  # Figure 6(b)
EXP4_MC_SAMPLES_PAPER = 1_000_000  # Monte Carlo cross-check sample size
EXP4_MC_SAMPLES_RUN = 1_000_000  # executed Monte Carlo sample size
EXP4_PERTURB = [0.02, 0.05, 0.1]  # relative perturbations of (d, m) in the contract perturbation test; not in the paper

# Paper-reported values (Sec. 5.1 text and Figure 3-6 tables). (d, m) pairs; d only for stop-loss cases.
PAPER_EX_DUET_LQ12 = 1.7472  # Ex_{0.9}^{P,Q}(X), lambda_Q = 1.2; Sec. 5.1
PAPER_R_AT_EX_LQ12 = 0.7051  # r(Ex), lambda_Q = 1.2; Sec. 5.1
PAPER_FIG3 = {1.2: (0.46, 3.66), 1.0: (0.40, None), 0.5: (0.38, None)}  # Sec. 5.1 text
PAPER_FIG3_R4 = {1.2: 0.81, 1.0: 0.40, 0.5: 0.38}  # Figure 3 table, R*(4)
PAPER_FIG4A = {1.0: (0.36, 4.9), 1.2: (0.45, 4.1), 1.4: (0.56, 3.3), 1.6: (0.65, 2.7), 1.8: (0.73, 2.1), 2.0: (0.77, 1.4)}  # Figure 4(a) table
PAPER_FIG4A_SPEC = {1.0: (0.36, 4.9), 1.2: (0.42, 4.0), 1.4: (0.52, 3.2), 1.6: (0.62, 2.3), 1.8: (0.72, 1.7), 2.0: (0.79, 1.45)}  # alternative read-off of the same panel
PAPER_FIG4A_TEXT = {1.0: (0.39, 4.91), 2.0: (0.79, 1.46)}  # Sec. 5.1 text endpoints
PAPER_FIG4B = {0.5: 0.381, 0.6: 0.384, 0.7: 0.386, 0.8: 0.389, 0.9: 0.392, 1.0: 0.399}  # Figure 4(b) table
PAPER_FIG5A = {0.70: (1.05, 1.3), 0.75: (0.83, 1.8), 0.80: (0.68, 2.35), 0.85: (0.56, 2.95), 0.90: (0.47, 3.6), 0.95: (0.39, 4.4), 0.99: (0.34, 6.1)}  # Figure 5(a)
PAPER_FIG5B = {0.70: 0.68, 0.75: 0.56, 0.80: 0.49, 0.85: 0.44, 0.90: 0.39, 0.95: 0.36, 0.99: 0.34}  # Figure 5(b)
PAPER_FIG6A = {0.01: (0.0, 8.4), 0.10: (0.10, 5.5), 0.20: (0.22, 4.7), 0.30: (0.34, 4.05), 0.40: (0.45, 3.65), 0.50: (0.56, 3.4)}  # Figure 6(a)
PAPER_FIG6B = {0.0: 0.0, 0.1: 0.105, 0.2: 0.20, 0.3: 0.30, 0.4: 0.40, 0.5: 0.475}  # Figure 6(b)

# ---------------------------------------------------------------- exp_5: heterogeneous pricing, general threshold solution (Thm. 4.1, Prop. 4.1)
EXP5_ALPHA = 0.9  # expectile level of the policyholder; not specified in the paper for this experiment
EXP5_THETA = 0.4  # safety loading; not specified in the paper for this experiment
EXP5_LAMBDA_P = 1.0  # exponential rate under P
EXP5_LAMBDA_Q = [0.8, 1.0, 1.3]  # exponential rates of Q in the main cases; not specified in the paper
EXP5_GRID_CELLS = 3000  # cells of the engine grid
EXP5_BF_CELLS = 900  # cells of the LP brute-force grid
EXP5_BOUNDED_MP = 3.0  # M_P of the M_P < M_Q boundary case
EXP5_BOUNDED_MQ = 3.0  # M_Q of the M_P > M_Q boundary case
EXP5_BF_D0_POINTS = 41  # d0 grid points of the brute-force LP scan over [0, top]; not specified in the paper
EXP5_FINE_TOP = 8.0  # upper end of the uniform part of the layer grid (loss units); not specified in the paper
EXP5_TAIL_CELLS = 150  # geometric tail cells above EXP5_FINE_TOP; not specified in the paper
EXP5_VALUE_TOL = 2e-4  # tolerance for 'analytic value not worse than LP value' (discretisation error of the LP grid)
EXP5_BOUNDARY_TOL = 1e-6  # tolerance for the Remark 4.1 boundary checks on q

# ---------------------------------------------------------------- exp_6: distortion premium (Props. 4.2-4.3, Sec. 5.2, Figs. 7-8)
EXP6_ALPHA = 0.9  # expectile level; Sec. 5.2
EXP6_THETA = 0.4  # safety loading; Sec. 5.2
EXP6_LAMBDA_P = 1.0  # exponential rate under P; Sec. 5.2
EXP6_ETA = 0.6  # ES-distortion level; Sec. 5.2
EXP6_GAMMA = 1.2  # power-distortion exponent; Sec. 5.2
EXP6_ETA_SWEEP = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8]  # Figure 8(a) sweep (eta in [0, 0.7] plus table value 0.8)
EXP6_GAMMA_SWEEP = [1.0, 1.1, 1.2, 1.3, 1.4]  # Figure 8(b)
EXP6_FIG7_X = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]  # Figure 7 table
EXP6_BF_GRID = 400  # grid points per axis of the brute-force (d, m) search; not specified in the paper
EXP6_GRID_CELLS = 3000  # layer cells of the Prop. 4.1 cross-check grid; not specified in the paper
EXP6_FINE_TOP = 8.0  # upper end of the uniform part of that grid (loss units); not specified in the paper
EXP6_TAIL_CELLS = 150  # geometric tail cells above EXP6_FINE_TOP; not specified in the paper
PAPER_FIG7 = {"ES": [0.0, 0.5, 1.0, 1.5, 1.625, 1.75, 2.25], "benchmark": [0.0, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4], "power": [0.0, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33]}  # Figure 7 tables
PAPER_SEC52 = {"ES": (1.63, 2.39), "power": 0.32, "benchmark": 0.40}  # Sec. 5.2 text
PAPER_FIG8A = {0.0: (0.4, 4.9), 0.2: (0.65, 4.0), 0.4: (1.0, 3.4), 0.6: (1.6, 2.5), 0.8: (2.0, 2.0)}  # Figure 8(a) table
PAPER_FIG8A_TEXT = {0.0: (0.39, 4.91), 0.7: (2.04, 2.04)}  # Sec. 5.2 text endpoints
PAPER_FIG8B = {1.0: 0.40, 1.1: 0.35, 1.2: 0.32, 1.3: 0.29, 1.4: 0.267}  # Figure 8(b)

# exp_3 additional settings
EXP3_ALPHAS = [0.7, 0.8, 0.9, 0.95]  # alpha grid of the duet-expectile identity checks; not specified in the paper
EXP3_THETAS = [0.1, 0.4, 0.8]  # theta grid for the monotone-r checks; not specified in the paper
EXP3_LAMBDA_Q_GRID = [0.5, 0.8, 1.0, 1.2, 1.5]  # Q rates for the duet-expectile balance vs variational checks
EXP3_BF_D_POINTS = 41  # scan points of d in the brute-force LP search
EXP3_BF_TOL = 1e-3  # tolerated grid-induced gap between LP and analytic objective values
EXP3_BOUNDED_Q_RATE = 0.8  # exponential rate of Q in the M_Q > M_P test (not given in the paper)
EXP3_NONMONO_THETA = 0.1  # safety loading of the non-monotone-r example, chosen so that two separate ceded layers appear (not given in the paper)

# exp_4 reference values printed in the paper (Figures 3-6 tables and text of Sec. 5.1)
EXP4_PAPER_FIG3 = {1.2: (0.46, 3.66), 1.0: (0.40, None), 0.5: (0.38, None)}  # lambda_Q -> (d, m); Figure 3
EXP4_PAPER_FIG4A = {1.0: (0.36, 4.9), 1.2: (0.42, 4.0), 1.4: (0.52, 3.2), 1.6: (0.62, 2.3), 1.8: (0.72, 1.7), 2.0: (0.79, 1.45)}  # Figure 4(a)
EXP4_PAPER_FIG4A_TEXT = {1.0: (0.39, 4.91), 2.0: (0.79, 1.46)}  # endpoints quoted in the text of Sec. 5.1
EXP4_PAPER_FIG4B = {0.5: 0.3815, 0.6: 0.3847, 0.7: 0.3879, 0.8: 0.3911, 0.9: 0.3945, 1.0: 0.3987}  # Figure 4(b): d
EXP4_PAPER_FIG5A = {0.70: (1.03, 1.30), 0.75: (0.80, 1.70), 0.80: (0.67, 2.32), 0.85: (0.55, 2.90), 0.90: (0.46, 3.52), 0.95: (0.38, 4.28), 0.99: (0.34, 6.05)}  # Figure 5, lambda_Q=1.2
EXP4_PAPER_FIG5B = {0.70: 0.68, 0.75: 0.56, 0.80: 0.48, 0.85: 0.44, 0.90: 0.40, 0.95: 0.36, 0.99: 0.34}  # Figure 5, lambda_Q=0.8: d
EXP4_PAPER_FIG6A = {0.01: (0.02, 8.40), 0.10: (0.12, 5.60), 0.20: (0.22, 4.70), 0.30: (0.34, 4.00), 0.40: (0.45, 3.60), 0.50: (0.56, 3.40)}  # Figure 6, lambda_Q=1.2
EXP4_PAPER_FIG6B = {0.0: 0.00, 0.1: 0.10, 0.2: 0.20, 0.3: 0.30, 0.4: 0.39, 0.5: 0.48}  # Figure 6, lambda_Q=0.8: d
EXP4_PAPER_EX = 1.7472  # Ex_{0.9}^{P,Q}(X), lambda_Q=1.2; Sec. 5.1
EXP4_PAPER_R_EX = 0.7051  # r(Ex), lambda_Q=1.2; Sec. 5.1
EXP4_ROUND_TOL = 0.011  # tolerance for 'agrees with the paper to two decimals' (paper rounds to 2 decimals; m values read off a figure table)
EXP4_MC_SEED_OFFSET = 4  # offset added to SEED for the exp_4 Monte Carlo cross-check
