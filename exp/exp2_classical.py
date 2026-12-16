"""Experiment 2: classical expectile-based optimal insurance under the expected-value premium (Theorem 2.1).

Compares the closed-form stop-loss solution (Eqs. 2.14-2.15) with (a) a two-dimensional numerical
minimisation of H1(d;U_m) v H2(d;U_m), (b) a brute-force layerwise LP over the marginal retention q(t)
(Prop. 2.2-2.3), and (c) the P = Q specialisation of Proposition 3.6.

Run from the repository root:  python -m exp.exp2_classical [--full]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src.classical import numeric_two_dim, stop_loss_solution
from src.distributions import Capped, Law
from src.duet import prop_3_6
from src.expectile import beta_of, expectile
from src.layers import Problem, make_edges, solve_lp
from exp.exp1_variational import build_law


def analytic_value(sol: dict) -> float:
    """Optimal Ex_alpha(T_f*(X)) of the analytic solution."""
    return float(sol["value"])


def brute_force(law: Law, alpha: float, theta: float, n_cells: int, n_d: int, m_star: float) -> dict:
    """Layerwise LP (Sec. 2): min over d in [0, Ex] of the epigraph LP in q, plus a local d refinement."""
    ex = expectile(law, alpha)
    top = law.horizon()
    fine = min(top, 6.0 * law.mean)
    edges = make_edges(fine, n_cells, top, n_tail=100)
    prob = Problem(law, law, alpha, theta, edges, "duet")  # P = Q: duet problem collapses to the classical one
    grid = np.linspace(0.0, ex, n_d)
    vals = prob.scan(grid, solve_lp)
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n_d - 1)]
    fine_grid = np.linspace(lo, hi, 21)
    fv = prob.scan(fine_grid, solve_lp)
    j = int(np.argmin(fv))
    d_best = float(fine_grid[j])
    out = prob.inner(d_best, solve_lp)
    q = out["q"]
    e = out["edges"]
    mid = 0.5 * (e[:-1] + e[1:])
    h = np.diff(e)
    bang = float(np.mean(np.minimum(q, 1 - q) < 1e-6))
    ceded = mid[q < 0.5]
    lp_attach = float(ceded.min()) if len(ceded) else np.inf
    # survival-weighted L1 distance of the LP retention from the analytic stop-loss U_{m*}
    w = np.asarray(law.upper(e), dtype=float)
    w = w[:-1] - w[1:]
    q_u = (mid < m_star).astype(float)
    dev = float((w * np.abs(q - q_u)).sum())
    is_stop_loss = dev < C.EXP2_BF_SHAPE_TOL * law.mean
    return {"value": float(fv[j]) + (1.0 + theta) * law.mean, "d": d_best, "lp_attachment": lp_attach,
            "bang_bang_fraction": bang, "lp_is_stop_loss": is_stop_loss, "stop_loss_weighted_dev": dev, "ceded_width": float(h[q < 0.5].sum())}


def sweep(n_d_numeric: int) -> pd.DataFrame:
    """Analytic vs two-dimensional numerical optimum over (law, alpha, theta)."""
    rows = []
    for name, spec in C.EXP2_LAWS.items():
        law = build_law(spec)
        for a in C.EXP2_ALPHAS:
            b = beta_of(a)
            for th in C.EXP2_THETAS:
                sol = stop_loss_solution(law, a, th)
                num = numeric_two_dim(law, a, th, n_d_numeric)
                v_ana = analytic_value(sol)
                v_none = expectile(law, a)  # no insurance
                rows.append({
                    "law": name, "alpha": a, "theta": th, "beta": b, "regime_insurance": sol["insurance"],
                    "d_star": sol["d_star"], "m_star": sol["m_star"], "coverage_m_minus_d": sol["m_star"] - sol["d_star"],
                    "value_analytic": v_ana, "value_no_insurance": v_none,
                    "value_numeric_2d": num["value"], "d_numeric": num["d"], "m_numeric": num["m"],
                    "abs_gap_analytic_vs_numeric": abs(v_ana - num["value"]),
                    "analytic_le_numeric": v_ana <= num["value"] + 1e-9,
                    "no_insurance_optimal_when_beta_le_theta": (not sol["insurance"]) and abs(num["value"] - v_none) < 1e-7
                    if b <= th else np.nan,
                })
    return pd.DataFrame(rows)


def p_equals_q_check(law_specs: dict) -> pd.DataFrame:
    """Proposition 3.6 with P = Q must recover Theorem 2.1 (psi = beta - theta)."""
    rows = []
    for name, spec in law_specs.items():
        law = build_law(spec)
        for a, th in [(0.9, 0.4), (0.8, 0.2), (0.95, 1.0)]:
            sol = stop_loss_solution(law, a, th)
            p36 = prop_3_6(law, law, a, th)
            rows.append({"law": name, "alpha": a, "theta": th, "m_thm21": sol["m_star"], "m_prop36": p36.get("m_star", np.inf),
                         "value_thm21": sol["value"], "value_prop36": p36.get("value", np.nan),
                         "abs_diff_value": abs(sol["value"] - p36.get("value", np.nan))})
    return pd.DataFrame(rows)


def plot_indemnity(out: Path) -> None:
    """Optimal stop-loss indemnity f*(x) = (x - m*)_+ and m* against alpha and theta (Exponential(1))."""
    law = build_law(C.EXP2_LAWS["Exponential(1)"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    x = np.linspace(0, 8, 400)
    for a in (0.8, 0.9, 0.99):
        s = stop_loss_solution(law, a, 0.4)
        axes[0].plot(x, np.maximum(x - s["m_star"], 0.0) if s["insurance"] else 0 * x, label=f"alpha={a}, m*={s['m_star']:.2f}")
    axes[0].set(title="f*(x), theta=0.4", xlabel="loss x", ylabel="indemnity")
    axes[0].legend()
    for th in (0.0, 0.5, 1.0, 3.0):
        al = np.linspace(0.55, 0.99, 45)
        m = [stop_loss_solution(law, a, th)["m_star"] for a in al]
        axes[1].plot(al, np.minimum(m, 12), label=f"theta={th}")
    axes[1].set(title="m* vs alpha (inf shown as 12)", xlabel="alpha", ylabel="m*")
    axes[1].legend()
    for a in (0.7, 0.9, 0.99):
        th = np.linspace(0.0, beta_of(a), 60)
        m = [stop_loss_solution(law, a, t)["m_star"] for t in th]
        axes[2].plot(th, np.minimum(m, 12), label=f"alpha={a} (beta={beta_of(a):.1f})")
    axes[2].set(title="m* vs theta", xlabel="theta", ylabel="m*")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out / "exp2_indemnity.png", dpi=130)
    plt.close(fig)


def main(full: bool = False) -> None:
    out = Path(C.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    df = sweep(C.EXP2_NUMERIC_D_POINTS)
    df.to_csv(out / "exp2_sweep.csv", index=False)
    bf_rows = []
    for name, a, th in C.EXP2_BF_CASES:
        law = build_law(C.EXP2_LAWS[name])
        sol = stop_loss_solution(law, a, th)
        bf = brute_force(law, a, th, C.EXP2_BF_CELLS, C.EXP2_BF_D0_POINTS, sol["m_star"])
        bf_rows.append({"law": name, "alpha": a, "theta": th, "value_analytic": sol["value"], "value_bruteforce_lp": bf["value"],
                        "gap_bf_minus_analytic": bf["value"] - sol["value"], "m_star": sol["m_star"], "d_star": sol["d_star"],
                        "d_bruteforce": bf["d"], "lp_attachment": bf["lp_attachment"],
                        "bang_bang_fraction": bf["bang_bang_fraction"], "lp_is_stop_loss": bf["lp_is_stop_loss"], "stop_loss_weighted_dev": bf["stop_loss_weighted_dev"],
                        "within_tol": abs(bf["value"] - sol["value"]) <= C.EXP2_BF_TOL})
    bf_df = pd.DataFrame(bf_rows)
    bf_df.to_csv(out / "exp2_bruteforce.csv", index=False)
    pq = p_equals_q_check(C.EXP2_LAWS)
    pq.to_csv(out / "exp2_p_equals_q.csv", index=False)
    ins = df[df["regime_insurance"]]
    mono_rows = []
    for name in C.EXP2_LAWS:
        for th in (0.2, 0.5):
            s = df[(df["law"] == name) & (df["theta"] == th) & df["regime_insurance"]].sort_values("alpha")
            mono_rows.append({"law": name, "theta": th, "coverage_increasing_in_alpha": bool(np.all(np.diff(s["m_star"].clip(upper=1e6)) <= 1e-9)) if len(s) > 1 else np.nan})
    mono = pd.DataFrame(mono_rows)
    mono.to_csv(out / "exp2_comparative_statics.csv", index=False)
    summary = pd.DataFrame([{
        "n_cases": len(df), "n_insurance_regime": int(len(ins)), "n_no_insurance_regime": int((~df["regime_insurance"]).sum()),
        "max_abs_gap_analytic_vs_numeric_2d": df["abs_gap_analytic_vs_numeric"].max(),
        "all_analytic_le_numeric": bool(df["analytic_le_numeric"].all()),
        "all_beta_le_theta_no_insurance": bool(df["no_insurance_optimal_when_beta_le_theta"].dropna().all()),
        "bruteforce_max_abs_gap": bf_df["gap_bf_minus_analytic"].abs().max(),
        "bruteforce_min_gap": bf_df["gap_bf_minus_analytic"].min(),
        "bruteforce_all_within_tol": bool(bf_df["within_tol"].all()),
        "bruteforce_all_bang_bang_stop_loss": bool(bf_df["lp_is_stop_loss"].all()),
        "prop36_max_abs_diff_value": pq["abs_diff_value"].max(),
        "all_coverage_increasing_in_alpha": bool(mono["coverage_increasing_in_alpha"].dropna().all()),
    }])
    summary.to_csv(out / "exp2_summary.csv", index=False)
    plot_indemnity(out)
    print(summary.T.to_string())
    print(bf_df.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper-level (full) configuration")
    main(ap.parse_args().full)
