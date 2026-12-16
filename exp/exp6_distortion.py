"""Experiment 6: distortion premium principles with heterogeneous beliefs (Props. 4.2-4.3, Sec. 5.2, Figs. 7-8).

S_X^Q = g(S_X^P) with S_X^P(t) = exp(-lambda_P t).  Concave g_{ES,eta} -> limited stop-loss W_{d*,m*} (Prop. 4.2),
convex g_gamma(u) = u^gamma -> stop-loss U_{m(d*)} (Prop. 4.3).  Each analytic solution is cross-checked by a
brute-force (d, m) search and by the general threshold solution of Prop. 4.1 (the same optimisation problem).

Run from the repository root:  python -m exp.exp6_distortion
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
from src.distortion import (brute_force_dm, es_distortion, non_cheap, power_distortion, prop_4_2, prop_4_3,
                            retained_loss)
from src.distributions import Distorted, Exponential, ExpExpectedShortfallDistortion, Law
from src.expectile import beta_of, expectile
from src.layers import make_edges
from src.pricing import prop_4_1


def build(kind: str, par: float) -> tuple[Law, Law]:
    """(P, Q) for the benchmark ('benchmark'), the ES distortion with eta=par ('ES') or u^par ('power')."""
    P = Exponential(C.EXP6_LAMBDA_P)
    if kind == "benchmark":
        return P, P
    if kind == "ES":
        return P, ExpExpectedShortfallDistortion(C.EXP6_LAMBDA_P, par)
    if kind == "power":
        return P, Exponential(par * C.EXP6_LAMBDA_P)  # g(exp(-t)) = exp(-gamma t)
    raise ValueError(kind)


def solve(kind: str, par: float) -> dict:
    """Optimal retention: Prop. 4.2 for concave g (and the benchmark), Prop. 4.3 for convex g."""
    P, Q = build(kind, par)
    a, th = C.EXP6_ALPHA, C.EXP6_THETA
    ex = float(expectile(P, a))
    sol = prop_4_3(P, Q, a, th) if kind == "power" else prop_4_2(P, Q, a, th)
    if not sol["insurance"]:
        return {"kind": kind, "par": par, "family": "none", "insurance": False, "d": ex, "m": ex, "ex": ex,
                "value": ex, "non_cheap": non_cheap(P, Q, th)}
    fam = "U" if kind == "power" else "W"
    m = sol["m_star"]
    # reported deductible: stop-loss attachment m(d*) for U, the pair (d*, m*) for W
    d = m if fam == "U" else sol["d_star"]
    return {"kind": kind, "par": par, "family": fam, "insurance": True, "d": d, "m": m, "d_star": sol["d_star"], "ex": ex,
            "value": sol["objective"] + (1.0 + th) * Q.mean, "non_cheap": non_cheap(P, Q, th)}


def cross_check(kind: str, par: float) -> dict:
    """Brute-force (d, m) search and the Prop. 4.1 threshold solution of the same problem."""
    P, Q = build(kind, par)
    a, th = C.EXP6_ALPHA, C.EXP6_THETA
    s = solve(kind, par)
    bf = brute_force_dm(P, Q, a, th, n=C.EXP6_BF_GRID)
    top = max(P.horizon(), Q.horizon())
    edges = make_edges(min(top, C.EXP6_FINE_TOP), C.EXP6_GRID_CELLS, top, n_tail=C.EXP6_TAIL_CELLS)
    p41 = prop_4_1(P, Q, a, th, edges, top)
    shift = (1.0 + th) * Q.mean
    return {"kind": kind, "par": par, "analytic_value": s["value"], "brute_force_value": bf["value"] + shift,
            "brute_force_family": bf["family"], "brute_force_d": bf["d"], "brute_force_m": bf["m"],
            "prop_4_1_value": p41["value"],
            "analytic_minus_brute_force": s["value"] - (bf["value"] + shift),
            "analytic_minus_prop_4_1": s["value"] - p41["value"]}


def paper_ref(table: dict, key) -> tuple[float, float]:
    v = table.get(key, (np.nan, np.nan))
    return (v, np.nan) if np.isscalar(v) else v


def main() -> None:
    out = Path(C.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    th, a = C.EXP6_THETA, C.EXP6_ALPHA

    base = [solve("benchmark", 0.0), solve("ES", C.EXP6_ETA), solve("power", C.EXP6_GAMMA)]
    for r, ref in zip(base, (C.PAPER_SEC52["benchmark"], C.PAPER_SEC52["ES"], C.PAPER_SEC52["power"])):
        r["paper_d"], r["paper_m"] = paper_ref({0: ref}, 0)
    base_t = pd.DataFrame(base)
    base_t.to_csv(out / "exp6_baseline.csv", index=False)

    checks = pd.DataFrame([cross_check("benchmark", 0.0), cross_check("ES", C.EXP6_ETA), cross_check("power", C.EXP6_GAMMA)])
    checks.to_csv(out / "exp6_cross_checks.csv", index=False)

    # classical Theorem 2.1 for the homogeneous benchmark
    cl = stop_loss_solution(Exponential(C.EXP6_LAMBDA_P), a, th)
    bench = pd.DataFrame([{"thm_2_1_d_star": cl["d_star"], "thm_2_1_m_star": cl["m_star"], "prop_4_2_d_star": base[0]["d_star"],
                           "prop_4_2_m_star": base[0]["m"], "thm_2_1_value": cl["value"], "prop_4_2_value": base[0]["value"]}])
    bench.to_csv(out / "exp6_benchmark_thm21.csv", index=False)

    # Figure 8(a): eta sweep
    f8a = pd.DataFrame([solve("ES", e) for e in C.EXP6_ETA_SWEEP])
    f8a["paper_d"] = [paper_ref(C.PAPER_FIG8A, e)[0] for e in f8a["par"]]
    f8a["paper_m"] = [paper_ref(C.PAPER_FIG8A, e)[1] for e in f8a["par"]]
    f8a["paper_text_d"] = [paper_ref(C.PAPER_FIG8A_TEXT, e)[0] for e in f8a["par"]]
    f8a["paper_text_m"] = [paper_ref(C.PAPER_FIG8A_TEXT, e)[1] for e in f8a["par"]]
    f8a.to_csv(out / "exp6_fig8a.csv", index=False)

    # Figure 8(b): gamma sweep
    f8b = pd.DataFrame([solve("power", g) for g in C.EXP6_GAMMA_SWEEP])
    f8b["paper_d"] = [C.PAPER_FIG8B[g] for g in f8b["par"]]
    f8b["abs_diff_d"] = (f8b["d"] - f8b["paper_d"]).abs()
    f8b.to_csv(out / "exp6_fig8b.csv", index=False)

    # Figure 7: retained loss R*(x)
    fig7 = []
    labels = {"ES": base[1], "benchmark": base[0], "power": base[2]}
    for name, r in labels.items():
        for i, x in enumerate(C.EXP6_FIG7_X):
            if r["family"] == "W":
                R = float(retained_loss(x, r["d_star"], r["m"], "W"))
            elif r["family"] == "U":
                R = float(retained_loss(x, 0.0, r["m"], "U"))
            else:
                R = x
            fig7.append({"distortion": name, "x": x, "R_star": R, "paper_R": C.PAPER_FIG7[name][i]})
    fig7 = pd.DataFrame(fig7)
    fig7.to_csv(out / "exp6_fig7_table.csv", index=False)

    x = np.linspace(0, 4, 401)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for name, r in labels.items():
        y = retained_loss(x, r.get("d_star", 0.0), r["m"], r["family"] if r["family"] != "none" else "U")
        ax.plot(x, y, label=f"{name}")
    ax.plot(x, x, "k:", lw=0.8)
    ax.set(xlabel="loss x", ylabel="retained loss $R^*(x)$", title="Figure 7: optimal retention under distortions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "exp6_fig7.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.plot(f8a["par"], f8a["d"], "o-", label="d")
    ax.plot(f8a["par"], f8a["m"], "s-", label="m")
    ax.set(xlabel="$\\eta$", ylabel="contract parameter", title="Figure 8(a): ES distortion")
    ax.legend()
    ax = axes[1]
    ax.plot(f8b["par"], f8b["d"], "o-", label="d (this replication)")
    ax.plot(f8b["par"], f8b["paper_d"], "x--", label="d (paper)")
    ax.set(xlabel="$\\gamma$", ylabel="deductible", title="Figure 8(b): power distortion")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "exp6_fig8.png", dpi=130)
    plt.close(fig)

    ins = f8a[f8a["insurance"]]
    nocov = f8a[~f8a["insurance"]]
    w = base_t[base_t["kind"] == "ES"].iloc[0]
    summary = {
        "es_d": float(w["d"]), "es_m": float(w["m"]), "es_paper_d": C.PAPER_SEC52["ES"][0], "es_paper_m": C.PAPER_SEC52["ES"][1],
        "power_d": float(base_t.loc[2, "d"]), "power_paper_d": C.PAPER_SEC52["power"],
        "benchmark_d_prop_4_2": float(base_t.loc[0, "d"]), "benchmark_m_prop_4_2": float(base_t.loc[0, "m"]),
        "benchmark_d_star": float(base[0]["d_star"]),
        "benchmark_paper_d": C.PAPER_SEC52["benchmark"],
        "all_non_cheap": bool(base_t["non_cheap"].all()),
        "max_abs_analytic_minus_brute_force": float(checks["analytic_minus_brute_force"].abs().max()),
        "max_abs_analytic_minus_prop_4_1": float(checks["analytic_minus_prop_4_1"].abs().max()),
        "min_analytic_minus_brute_force": float(checks["analytic_minus_brute_force"].min()),
        "fig8a_d_increasing": bool(np.all(np.diff(ins["d"]) >= -1e-9)), "fig8a_m_decreasing": bool(np.all(np.diff(ins["m"]) <= 1e-9)),
        "fig8a_first_no_insurance_eta": float(nocov["par"].min()) if len(nocov) else float("nan"),
        "fig8a_last_insurance_eta": float(ins["par"].max()),
        "fig8b_d_decreasing": bool(np.all(np.diff(f8b["d"]) <= 1e-9)), "fig8b_max_abs_diff_d": float(f8b["abs_diff_d"].max()),
        "fig8b_d_at_gamma_1": float(f8b.loc[0, "d"]), "fig8b_d_at_gamma_1.4": float(f8b.loc[4, "d"]),
        "es_coverage_less_than_benchmark": bool(float(w["d"]) > float(base[0]["d_star"])),
        "power_deductible_below_benchmark": bool(float(base_t.loc[2, "d"]) < float(base[0]["d_star"])),
    }
    pd.DataFrame([summary]).to_csv(out / "exp6_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    for name, df in (("baseline", base_t), ("cross_checks", checks), ("benchmark vs Thm 2.1", bench), ("fig8a", f8a), ("fig8b", f8b), ("fig7", fig7)):
        print(name)
        print(df.round(4).to_string())
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
