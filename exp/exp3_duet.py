"""Experiment 3: duet-expectile optimal insurance (Theorem 3.1, Propositions 3.2-3.6).

Checks (i) the balance equation vs the variational representation (3.2), (ii) the threshold
rule (3.12) vs a layerwise LP, (iii) Props. 3.5/3.6 vs the general Prop. 3.4 and a brute-force
LP over (d, q), including direct evaluation of the duet expectile of the retained loss,
(iv) the P = Q reduction to Theorem 2.1, (v) a non-monotone r(t) example and (vi) M_Q > M_P.

Run from the repository root:  python -m exp.exp3_duet [--full]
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
from src.classical import stop_loss_solution
from src.distributions import Capped, Exponential, Law, Mixture, Uniform
from src.duet import outer_upper_bound, prop_3_4, prop_3_5, prop_3_6, ratio_psi
from src.expectile import beta_of, duet_expectile, duet_variational_min
from src.layers import Problem, cell_integrals, contract_q, make_edges, retained_duet_expectile, retained_moments, solve_lp, solve_threshold


def local_dominance(P: Law, Q: Law, alpha: float, upto: float, n: int = 2000) -> bool:
    """alpha Q(X>t) >= (1-alpha) P(X>t) for 0 <= t <= upto (local condition of Prop. 3.2)."""
    t = np.linspace(0.0, upto, n)
    return bool(np.all(alpha * np.asarray(Q.sf(t)) >= (1 - alpha) * np.asarray(P.sf(t)) - 1e-14))


def grid_edges(P: Law, Q: Law, n_fine: int, extra=()) -> np.ndarray:
    top = max(P.horizon(), Q.horizon())
    return make_edges(min(top, 8.0), n_fine, top, n_tail=150, extra=extra)


def direct_value(P: Law, Q: Law, alpha: float, theta: float, edges: np.ndarray, q: np.ndarray) -> float:
    """Ex_alpha^{P,Q}(T_f(X)) for the retention R given by cell retentions q:
    T = R(X) + (1+theta) E^P[X - R(X)] (translation invariance), duet expectile of R(X) computed by root finding."""
    mean_r = retained_moments(edges, q, P, 0.0)[0]
    return retained_duet_expectile(edges, q, P, Q, alpha) + (1.0 + theta) * (P.mean - mean_r)


def lp_search(P: Law, Q: Law, alpha: float, theta: float, n_cells: int, n_d: int) -> dict:
    """Brute force: LP over q for each d on a grid, then refinement of d; returns objective and q."""
    ex = outer_upper_bound(P, Q, alpha)
    edges = grid_edges(P, Q, n_cells)
    prob = Problem(P, Q, alpha, theta, edges, "duet")
    grid = np.linspace(0.0, ex, n_d)
    vals = prob.scan(grid, solve_lp)
    i = int(np.argmin(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n_d - 1)]
    fine = np.linspace(lo, hi, 15)
    fv = prob.scan(fine, solve_lp)
    j = int(np.argmin(fv))
    out = prob.inner(float(fine[j]), solve_lp)
    return {"value": float(fv[j]) + (1 + theta) * P.mean, "d": float(fine[j]), "q": out["q"], "edges": out["edges"]}


def ceded_layers(P: Law, edges: np.ndarray, q: np.ndarray, tol: float = 1e-10) -> list[tuple[float, float]]:
    """Maximal intervals of cells with q < 1/2 carrying positive P-survival mass (ceded layers)."""
    w = cell_integrals(P, edges)
    ceded = (q < 0.5) & (w > tol)
    out, start = [], None
    for i, c in enumerate(ceded):
        if c and start is None:
            start = edges[i]
        if not c and start is not None:
            out.append((float(start), float(edges[i])))
            start = None
    if start is not None:
        out.append((float(start), float(edges[-1])))
    return out


def weighted_l1(P: Law, edges: np.ndarray, qa: np.ndarray, qb: np.ndarray) -> float:
    return float((cell_integrals(P, edges) * np.abs(qa - qb)).sum())


def duet_variational_check() -> pd.DataFrame:
    """Prop. 3.2: min_d V(d) = Ex^{P,Q}_alpha(X) and argmin = Ex whenever the dominance condition holds."""
    P = Exponential(C.EXP3_LAMBDA_P)
    rows = []
    for lq in C.EXP3_LAMBDA_Q_GRID:
        Q = Exponential(lq)
        for a in C.EXP3_ALPHAS:
            ex = duet_expectile(P, Q, a)
            v, darg = duet_variational_min(P, Q, a)
            rows.append({"lambda_Q": lq, "alpha": a, "duet_expectile": ex, "variational_min": v, "argmin_d": darg,
                         "abs_err_value": abs(v - ex), "abs_err_argmin": abs(darg - ex),
                         "global_dominance": bool(lq <= C.EXP3_LAMBDA_P),
                         "local_dominance": local_dominance(P, Q, a, ex)})
    return pd.DataFrame(rows)


def threshold_vs_lp() -> pd.DataFrame:
    """Lemma-B.1-style check: threshold rule (3.12) (Lagrangian) vs LP for fixed d."""
    rows = []
    cases = {"lambda_Q=1.2 (r decreasing)": C.EXP3_LAMBDA_Q_DECREASING_R, "lambda_Q=0.5 (r increasing)": C.EXP3_LAMBDA_Q_INCREASING_R}
    P = Exponential(C.EXP3_LAMBDA_P)
    for label, lq in cases.items():
        Q = Exponential(lq)
        edges = grid_edges(P, Q, C.EXP3_BF_CELLS)
        prob = Problem(P, Q, C.EXP3_ALPHA, C.EXP3_THETA, edges, "duet")
        for d in (0.1, 0.3, 0.46, 0.8, 1.2, 1.7):
            thr, lp = prob.inner(d, solve_threshold), prob.inner(d, solve_lp)
            rows.append({"case": label, "d": d, "value_threshold": thr["value"], "value_lp": lp["value"],
                         "abs_diff": abs(thr["value"] - lp["value"]),
                         "q_weighted_l1": weighted_l1(P, thr["edges"], thr["q"], lp["q"]), "k_lambda": thr["lam"]})
    return pd.DataFrame(rows)


def monotone_cases(full: bool) -> pd.DataFrame:
    """Props. 3.5 (decreasing r) and 3.6 (increasing r) vs Prop. 3.4 engine, direct evaluation and LP."""
    P = Exponential(C.EXP3_LAMBDA_P)
    rows = []
    for label, lq, fam in (("decreasing r (lambda_Q=1.2)", C.EXP3_LAMBDA_Q_DECREASING_R, "W"),
                           ("increasing r (lambda_Q=0.5)", C.EXP3_LAMBDA_Q_INCREASING_R, "U")):
        Q = Exponential(lq)
        for a in C.EXP3_ALPHAS:
            for th in C.EXP3_THETAS:
                an = prop_3_5(P, Q, a, th) if fam == "W" else prop_3_6(P, Q, a, th)
                ex = outer_upper_bound(P, Q, a)
                edges0 = grid_edges(P, Q, C.EXP3_GRID_N // 3)
                gen = prop_3_4(P, Q, a, th, edges0)
                if an["insurance"]:
                    d, m = an.get("d_star", 0.0), an["m_star"]
                    kind, dd = ("W", d) if fam == "W" else ("U", d)
                    edges = grid_edges(P, Q, C.EXP3_GRID_N // 3, extra=[d, m])
                    q = contract_q(edges, kind, d, m)
                    v_dir = direct_value(P, Q, a, th, edges, q)
                else:
                    d, m = np.nan, np.inf
                    v_dir = duet_expectile(P, Q, a)
                row = {"case": label, "alpha": a, "theta": th, "insurance": an["insurance"], "d_star": d, "m_star": m,
                       "value_analytic": an.get("value", v_dir), "value_direct_eval": v_dir, "value_prop34": gen["value"],
                       "d_prop34": gen["d_star"], "abs_diff_prop34": abs(gen["value"] - an.get("value", v_dir)),
                       "abs_diff_direct": abs(v_dir - an.get("value", v_dir)),
                       "local_dominance": local_dominance(P, Q, a, ex)}
                if (a, th) in ((C.EXP3_ALPHA, C.EXP3_THETA),) or full:
                    lp = lp_search(P, Q, a, th, C.EXP3_BF_CELLS, C.EXP3_BF_D_POINTS)
                    row.update(value_lp=lp["value"], lp_gap=lp["value"] - row["value_analytic"],
                               lp_d=lp["d"])
                rows.append(row)
    return pd.DataFrame(rows)


def p_equals_q() -> pd.DataFrame:
    """With P = Q: Prop. 3.4 recovers Theorem 2.1 (psi = beta - theta)."""
    P = Exponential(C.EXP3_LAMBDA_P)
    rows = []
    for a, th in ((0.9, 0.4), (0.8, 0.2), (0.95, 1.0), (0.7, 0.5)):
        edges = grid_edges(P, P, C.EXP3_GRID_N // 3)
        gen = prop_3_4(P, P, a, th, edges)
        thm = stop_loss_solution(P, a, th)
        rows.append({"alpha": a, "theta": th, "beta": beta_of(a), "value_prop34": gen["value"], "value_thm21": thm["value"],
                     "abs_diff": abs(gen["value"] - thm["value"]), "psi_equals_beta_minus_theta":
                     abs(float(ratio_psi(P, P, a, th, 0.7)) - (beta_of(a) - th)) < 1e-12})
    return pd.DataFrame(rows)


def structure_case(name: str, P: Law, Q: Law, a: float, th: float, full: bool) -> tuple[dict, tuple]:
    """General Prop. 3.4 solution vs LP for a (P, Q) pair; reports the ceded-layer structure."""
    edges0 = grid_edges(P, Q, C.EXP3_GRID_N // 3)
    gen = prop_3_4(P, Q, a, th, edges0)
    v_dir = direct_value(P, Q, a, th, gen["edges"], gen["q"])
    lp = lp_search(P, Q, a, th, C.EXP3_BF_CELLS, C.EXP3_BF_D_POINTS)
    layers = ceded_layers(P, gen["edges"], gen["q"])
    ex = outer_upper_bound(P, Q, a)
    top_P = P.ess_sup
    above = gen["edges"][:-1] >= top_P if np.isfinite(top_P) else np.zeros(len(gen["q"]), bool)
    row = {"case": name, "alpha": a, "theta": th, "value_prop34": gen["value"], "value_direct_eval": v_dir,
           "value_lp": lp["value"], "gap_lp_minus_prop34": lp["value"] - gen["value"], "d_prop34": gen["d_star"], "d_lp": lp["d"],
           "n_ceded_layers": len(layers), "ceded_layers": "; ".join(f"[{s:.3f},{e:.3f})" for s, e in layers),
           "local_dominance": local_dominance(P, Q, a, ex), "duet_expectile": ex,
           "max_q_above_M_P": float(gen["q"][above].max()) if above.any() else np.nan}
    return row, (gen["edges"], gen["q"], lp["edges"], lp["q"])


def plot_structures(structs: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, len(structs), figsize=(5 * len(structs), 3.6), sharey=True)
    for ax, (name, (edges, q, ledges, lq)) in zip(np.atleast_1d(axes), structs.items()):
        mid, lmid = 0.5 * (edges[:-1] + edges[1:]), 0.5 * (ledges[:-1] + ledges[1:])
        ax.step(mid, q, where="mid", label="Prop. 3.4 threshold rule")
        ax.step(lmid, lq, where="mid", ls="--", label="LP brute force")
        ax.set(title=name, xlabel="loss layer t", xlim=(0, 6))
        ax.set_ylabel("marginal retention R'(t)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "exp3_layers.png", dpi=130)
    plt.close(fig)


def main(full: bool = False) -> None:
    out = Path(C.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    var = duet_variational_check()
    var.to_csv(out / "exp3_duet_variational.csv", index=False)
    thr = threshold_vs_lp()
    thr.to_csv(out / "exp3_threshold_vs_lp.csv", index=False)
    mono = monotone_cases(full)
    mono.to_csv(out / "exp3_monotone.csv", index=False)
    pq = p_equals_q()
    pq.to_csv(out / "exp3_p_equals_q.csv", index=False)

    P = Exponential(C.EXP3_LAMBDA_P)
    mixQ = Mixture([Exponential(C.EXP3_MIX_RATE_LIGHT), Exponential(C.EXP3_MIX_RATE_HEAVY)],
                   [C.EXP3_MIX_WEIGHT_LIGHT, 1 - C.EXP3_MIX_WEIGHT_LIGHT])
    P_b = Uniform(C.EXP3_BOUNDED_MP)
    Q_b = Exponential(C.EXP3_BOUNDED_Q_RATE)
    structs, rows = {}, []
    for name, (PP, QQ) in {"non-monotone r (mixture Q)": (P, mixQ), "M_Q > M_P (P Uniform, Q Exponential)": (P_b, Q_b),
                           "decreasing r (lambda_Q=1.2)": (P, Exponential(1.2))}.items():
        row, st = structure_case(name, PP, QQ, C.EXP3_ALPHA, C.EXP3_NONMONO_THETA if "non-monotone" in name else C.EXP3_THETA, full)
        rows.append(row)
        structs[name] = st
    struct = pd.DataFrame(rows)
    struct.to_csv(out / "exp3_structures.csv", index=False)
    plot_structures(structs, out)

    ins = mono[mono["insurance"]]
    lp_rows = mono.dropna(subset=["value_lp"])
    summary = pd.DataFrame([{
        "var_max_abs_err_value_local_dominance": var[var.local_dominance]["abs_err_value"].max(),
        "var_max_abs_err_argmin_local_dominance": var[var.local_dominance]["abs_err_argmin"].max(),
        "var_n_cases_local_dominance": int(var.local_dominance.sum()), "var_n_cases": len(var),
        "threshold_vs_lp_max_abs_diff": thr["abs_diff"].max(), "threshold_vs_lp_max_q_l1": thr["q_weighted_l1"].max(),
        "monotone_n_cases": len(mono), "monotone_n_insurance": int(len(ins)),
        "monotone_max_abs_diff_prop34": mono["abs_diff_prop34"].max(), "monotone_max_abs_diff_direct": mono["abs_diff_direct"].max(),
        "monotone_lp_max_abs_gap": lp_rows["lp_gap"].abs().max(), "monotone_lp_min_gap": lp_rows["lp_gap"].min(),
        "pq_max_abs_diff": pq["abs_diff"].max(),
        "nonmonotone_n_ceded_layers": int(struct.iloc[0]["n_ceded_layers"]),
        "nonmonotone_gap_lp": float(struct.iloc[0]["gap_lp_minus_prop34"]),
        "bounded_max_q_above_M_P": float(struct.iloc[1]["max_q_above_M_P"]),
        "bounded_gap_lp": float(struct.iloc[1]["gap_lp_minus_prop34"]),
    }])
    summary.to_csv(out / "exp3_summary.csv", index=False)
    print(summary.T.to_string())
    print(struct.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="run the LP brute force on every (alpha, theta) of the grid")
    main(ap.parse_args().full)
