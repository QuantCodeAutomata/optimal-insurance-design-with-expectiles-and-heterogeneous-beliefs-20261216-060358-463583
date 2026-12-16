"""Experiment 5: heterogeneous beliefs in premium pricing (Theorem 4.1, Proposition 4.1, Remark 4.1).

Policyholder: classical expectile under P; insurer premium (1+theta) E^Q[f(X)].
The analytic threshold solution (Prop. 4.1) is compared with a layerwise LP over (d0, q).

Run from the repository root:  python -m exp.exp5_pricing
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src.classical import stop_loss_solution
from src.distributions import Exponential, Law, TruncatedExponential
from src.expectile import expectile
from src.layers import Problem, make_edges, retained_duet_expectile, retained_moments, solve_lp
from src.pricing import PricingCell, marginal_indices, prop_4_1


def grid(top: float, n_fine: int) -> np.ndarray:
    return make_edges(min(top, C.EXP5_FINE_TOP), n_fine, top, n_tail=C.EXP5_TAIL_CELLS)


def direct_value(P: Law, Q: Law, alpha: float, theta: float, edges: np.ndarray, q: np.ndarray) -> float:
    """Ex_alpha^P(T_f(X)) with T_f = R(X) + (1+theta) E^Q[X - R(X)], evaluated from the retained loss."""
    mean_q = retained_moments(edges, q, Q, 0.0)[0]
    return retained_duet_expectile(edges, q, P, P, alpha) + (1.0 + theta) * (Q.mean - mean_q)


def ceded_layers(edges: np.ndarray, q: np.ndarray, thr: float = 0.5) -> list[tuple[float, float]]:
    """Maximal intervals of cells with marginal retention below thr (ceded layers)."""
    out, start = [], None
    for i, v in enumerate(q):
        if v < thr and start is None:
            start = edges[i]
        if v >= thr and start is not None:
            out.append((float(start), float(edges[i])))
            start = None
    if start is not None:
        out.append((float(start), float(edges[-1])))
    return out


def xi_rule_agreement(P: Law, Q: Law, alpha: float, theta: float, sol: dict) -> float:
    """Share of non-tie cells where q equals the threshold rule in terms of xi_1, xi_2 (Eq. 4.6)."""
    k1 = sol["k_star"]
    if not (0.0 < k1 < np.inf):
        return float("nan")
    k2 = 1.0 / k1
    cell = PricingCell(P, Q, alpha, theta, sol["edges"], sol["d0"])
    mid = 0.5 * (cell.edges[:-1] + cell.edges[1:])
    xi1, xi2 = marginal_indices(P, Q, alpha, theta, mid)
    pred = np.where(cell.lo, xi1 < k1, xi2 < k2)
    valid = np.where(cell.lo, ~np.isnan(xi1), ~np.isnan(xi2))
    interior = (sol["q"] < 1e-9) | (sol["q"] > 1 - 1e-9)
    gap = np.where(cell.lo, np.abs(xi1 - k1), np.abs(xi2 - k2))
    use = valid & interior & (gap > 1e-6 * max(k1, 1.0))
    return float(np.mean(pred[use] == (sol["q"][use] > 0.5))) if use.any() else float("nan")


def run_case(name: str, P: Law, Q: Law, alpha: float, theta: float, top: float) -> tuple[dict, dict]:
    """Analytic Prop. 4.1 on the engine grid and brute-force LP on a coarser grid."""
    edges = grid(top, C.EXP5_GRID_CELLS)
    sol = prop_4_1(P, Q, alpha, theta, edges, top)
    ex = float(expectile(P, alpha))
    dval = direct_value(P, Q, alpha, theta, sol["edges"], sol["q"])

    bf_edges = grid(top, C.EXP5_BF_CELLS)
    prob = Problem(P, Q, alpha, theta, bf_edges, "pricing")
    shift = (1.0 + theta) * Q.mean
    ds = np.linspace(0.0, top, C.EXP5_BF_D0_POINTS)
    lp_scan = np.array([prob.value(float(d), solve_lp) for d in ds]) + shift
    i = int(np.argmin(lp_scan))
    lp_at_analytic = prob.inner(sol["d0_star"], solve_lp)
    lp_best = min(float(lp_scan[i]), float(lp_at_analytic["value"] + shift))
    sol_bf = prop_4_1(P, Q, alpha, theta, bf_edges, top)

    row = {"case": name, "alpha": alpha, "theta": theta, "ex_alpha_P": ex, "non_cheap": bool(shift >= P.mean),
           "d1": sol["d1"], "d2": sol["d2"], "d0_star": sol["d0_star"], "k_star": sol["k_star"],
           "G1": sol["G1"], "G2": sol["G2"], "G1_minus_G2": sol["G1"] - sol["G2"],
           "analytic_value": sol["value"], "analytic_value_on_LP_grid": sol_bf["value"],
           "direct_value_of_q": dval, "lp_value_scan_min": float(lp_scan[i]), "lp_d0_scan_argmin": float(ds[i]),
           "lp_value_at_analytic_d0": float(lp_at_analytic["value"] + shift), "lp_value_best": lp_best,
           "abs_gap_analytic_vs_lp": abs(sol_bf["value"] - lp_best), "abs_gap_direct_vs_analytic": abs(dval - sol["value"]),
           "analytic_not_worse_than_lp": bool(sol_bf["value"] <= lp_best + C.EXP5_VALUE_TOL),
           "d2_ge_expectile": bool(sol["d2"] >= ex - 1e-6),
           "d0_in_d1_d2": bool(sol["d1"] - 1e-9 <= sol["d0_star"] <= sol["d2"] + 1e-9),
           "xi_rule_agreement": xi_rule_agreement(P, Q, alpha, theta, sol),
           "ceded_layers": str([(round(a, 3), round(b, 3)) for a, b in ceded_layers(sol["edges"], sol["q"])])}
    return row, sol


def boundary_checks(sols: dict) -> pd.DataFrame:
    """Remark 4.1: layers above M_P retained when M_P < M_Q; layers above M_Q ceded when M_P > M_Q."""
    out = []
    for name, kind, bound in (("MP_lt_MQ", "retained", C.EXP5_BOUNDED_MP), ("MP_gt_MQ", "ceded", C.EXP5_BOUNDED_MQ)):
        sol = sols[name]
        e, q = sol["edges"], sol["q"]
        above = e[:-1] >= bound - 1e-12
        target = 1.0 if kind == "retained" else 0.0
        dev = float(np.abs(q[above] - target).max()) if above.any() else 0.0
        out.append({"case": name, "layers_above": bound, "expected": kind, "n_cells_above": int(above.sum()),
                    "max_abs_dev_from_expected": dev, "holds": bool(dev <= C.EXP5_BOUNDARY_TOL)})
    return pd.DataFrame(out)


def main() -> None:
    out = Path(C.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    a, th = C.EXP5_ALPHA, C.EXP5_THETA
    P = Exponential(C.EXP5_LAMBDA_P)
    cases = [(f"exp_lambdaQ_{lq}", P, Exponential(lq)) for lq in C.EXP5_LAMBDA_Q]
    cases.append(("MP_lt_MQ", TruncatedExponential(1.0, C.EXP5_BOUNDED_MP), Exponential(1.0)))
    cases.append(("MP_gt_MQ", P, TruncatedExponential(1.0, C.EXP5_BOUNDED_MQ)))
    rows, sols = [], {}
    for name, p, q in cases:
        top = max(p.horizon(), q.horizon())
        row, sol = run_case(name, p, q, a, th, top)
        rows.append(row)
        sols[name] = sol
    table = pd.DataFrame(rows)
    table.to_csv(out / "exp5_cases.csv", index=False)

    # Q = P reduction (Theorem 2.1)
    r_pp, sol_pp = run_case("Q_equals_P", P, P, a, th, P.horizon())
    cl = stop_loss_solution(P, a, th)
    ceded = ceded_layers(sol_pp["edges"], sol_pp["q"])
    mid = 0.5 * (sol_pp["edges"][:-1] + sol_pp["edges"][1:])
    pp = {"analytic_value": r_pp["analytic_value"], "classical_value_thm_2_1": cl["value"],
          "abs_value_diff": abs(r_pp["analytic_value"] - cl["value"]),
          "classical_d_star": cl["d_star"], "classical_m_star": cl["m_star"],
          "ceded_layers": str([(round(x, 3), round(y, 3)) for x, y in ceded]),
          "ceded_start": ceded[0][0] if ceded else np.nan,
          "retained_share_below_classical_d_star": float(np.mean(sol_pp["q"][mid < cl["d_star"]] > 0.5))}
    pd.DataFrame([pp]).to_csv(out / "exp5_q_equals_p.csv", index=False)

    bnd = boundary_checks(sols)
    bnd.to_csv(out / "exp5_boundary.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.linspace(0, 5, 501)
    for name, _, _ in cases[:3]:
        s = sols[name]
        e, q = s["edges"], s["q"]
        R = np.interp(x, e, np.concatenate([[0.0], np.cumsum(q * np.diff(e))]))
        ax.plot(x, R, label=f"{name} (d0*={s['d0_star']:.2f})")
    ax.plot(x, x, "k:", lw=0.8)
    ax.set(xlabel="loss x", ylabel="retained loss $R^*(x)$", title="Exp. 5: optimal retention, heterogeneous pricing")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "exp5_retention.png", dpi=130)
    plt.close(fig)

    xi = table["xi_rule_agreement"]
    summary = {"n_cases": len(rows), "max_abs_gap_analytic_vs_lp": float(table["abs_gap_analytic_vs_lp"].max()),
               "all_analytic_not_worse_than_lp": bool(table["analytic_not_worse_than_lp"].all()),
               "max_abs_gap_direct_vs_analytic": float(table["abs_gap_direct_vs_analytic"].max()),
               "all_G1_equal_G2": bool((table["G1_minus_G2"].abs() < 1e-6).all()),
               "all_non_cheap": bool(table["non_cheap"].all()), "all_d2_ge_expectile": bool(table["d2_ge_expectile"].all()),
               "all_d0_in_d1_d2": bool(table["d0_in_d1_d2"].all()),
               "min_xi_rule_agreement": float(xi.min()) if xi.notna().any() else float("nan"),
               "boundary_checks_hold": bool(bnd["holds"].all()), "q_equals_p_abs_value_diff": pp["abs_value_diff"]}
    pd.DataFrame([summary]).to_csv(out / "exp5_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(table.drop(columns=["ceded_layers"]).round(5).T.to_string())
    print(table[["case", "ceded_layers"]].to_string())
    print(pd.DataFrame([pp]).T.to_string())
    print(bnd.to_string())
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
