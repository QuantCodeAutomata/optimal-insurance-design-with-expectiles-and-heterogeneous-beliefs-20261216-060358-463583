"""Experiment 4: heterogeneous beliefs under a duet expectile, exponential losses (Sec. 5.1, Figures 3-6).

Run from the repository root:  python -m exp.exp4_exponential
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from data.generate_synthetic import sample_law
from src import config as C
from src.distortion import retained_loss
from src.distributions import Exponential
from src.duet import prop_3_5, prop_3_6
from src.expectile import duet_expectile
from src.layers import contract_q, make_edges, retained_duet_expectile, retained_moments


def solve(lq: float, alpha: float, theta: float, stop_loss: bool = False) -> dict:
    """Optimal contract: Prop. 3.5 (W_{d,m}) for lambda_Q >= lambda_P, Prop. 3.6 (U_m) for lambda_Q < lambda_P.

    stop_loss=True forces the Prop. 3.6 stop-loss form (used for lambda_Q = lambda_P, where r is constant and
    both forms are optimal: Figure 3 and Figure 4(b) report the stop-loss, Figure 4(a) the W form).
    """
    P, Q = Exponential(C.EXP4_LAMBDA_P), Exponential(lq)
    if lq >= C.EXP4_LAMBDA_P and not stop_loss:
        r = prop_3_5(P, Q, alpha, theta)
        kind = "W"
        d, m = (r["d_star"], r["m_star"]) if r["insurance"] else (np.nan, np.inf)
    else:
        r = prop_3_6(P, Q, alpha, theta)
        kind = "U"
        d, m = (r["d_star"], r["m_star"]) if r["insurance"] else (np.nan, np.inf)
    return {"lambda_Q": lq, "alpha": alpha, "theta": theta, "kind": kind, "insurance": r["insurance"],
            "d_star": d, "m_star": m, "reported_d": m if kind == "U" else d, "value": r.get("value", np.nan),
            "duet_expectile": duet_expectile(P, Q, alpha)}


def contract_value(lq: float, alpha: float, theta: float, kind: str, d: float, m: float) -> float:
    """Ex^{P,Q}_alpha(T_f(X)) of a contract by direct evaluation on a fine layer grid."""
    P, Q = Exponential(C.EXP4_LAMBDA_P), Exponential(lq)
    edges = make_edges(8.0, 4000, max(P.horizon(), Q.horizon()), extra=[x for x in (d, m) if np.isfinite(x)])
    q = contract_q(edges, kind, d, m)
    mean_r = retained_moments(edges, q, P, 0.0)[0]
    return retained_duet_expectile(edges, q, P, Q, alpha) + (1 + theta) * (P.mean - mean_r)


def perturbation_test(lq: float, alpha: float, theta: float, sol: dict) -> float:
    """Smallest value gain over a neighbourhood of (d, m) (>= 0 means the contract is locally optimal)."""
    base = contract_value(lq, alpha, theta, sol["kind"], sol["d_star"], sol["m_star"])
    worst = np.inf
    for eps in C.EXP4_PERTURB:
        for sd in (-1, 0, 1):
            for sm in (-1, 0, 1):
                if sd == 0 and sm == 0:
                    continue
                d = max(sol["d_star"] * (1 + sd * eps), 0.0)
                m = max(sol["m_star"] * (1 + sm * eps), d)
                if sol["kind"] == "U":  # one-parameter family: d is internal, perturb only m
                    if sd != 0:
                        continue
                    d = sol["d_star"]
                worst = min(worst, contract_value(lq, alpha, theta, sol["kind"], d, m) - base)
    return float(worst)


def mc_value(lq: float, alpha: float, theta: float, sol: dict, n: int, seed: int) -> float:
    """Monte Carlo value Ex^{P,Q}(T_f(X)): X~P, Q-expectations by importance weights dQ/dP."""
    rng = np.random.default_rng(seed)
    x = sample_law(Exponential(C.EXP4_LAMBDA_P), n, rng)
    w = (lq / C.EXP4_LAMBDA_P) * np.exp(-(lq - C.EXP4_LAMBDA_P) * x)
    r = retained_loss(x, sol["d_star"], sol["m_star"], sol["kind"])

    def phi(t: float) -> float:
        return alpha * np.mean(w * np.maximum(r - t, 0)) - (1 - alpha) * np.mean(np.maximum(t - r, 0))

    t = brentq(phi, 0.0, float(r.max()), xtol=1e-12)
    return float(t + (1 + theta) * np.mean(x - r))


def attach_paper(df: pd.DataFrame, key: str, ref: dict, with_m: bool) -> pd.DataFrame:
    df = df.copy()
    pd_ = [ref.get(k, (np.nan, np.nan) if with_m else np.nan) for k in df[key]]
    if with_m:
        df["paper_d"] = [p[0] for p in pd_]
        df["paper_m"] = [p[1] if p[1] is not None else np.nan for p in pd_]
        df["abs_diff_d"] = (df["d_star"] - df["paper_d"]).abs()
        df["abs_diff_m"] = (df["m_star"] - df["paper_m"]).abs()
    else:
        df["paper_d"] = pd_
        df["abs_diff_d"] = (df["reported_d"] - df["paper_d"]).abs()
    return df


def plot_fig3(out: Path) -> pd.DataFrame:
    x = np.linspace(0, 5, 501)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    rows = []
    for lq in C.EXP4_LAMBDA_Q_FIG3:
        s = solve(lq, C.EXP4_ALPHA, C.EXP4_THETA, stop_loss=lq <= C.EXP4_LAMBDA_P)
        ax.plot(x, retained_loss(x, s["d_star"], s["m_star"], s["kind"]), label=f"$\\lambda_Q$={lq}")
        for xv in C.EXP4_FIG3_X:
            rows.append({"lambda_Q": lq, "x": xv, "R_star": float(retained_loss(xv, s["d_star"], s["m_star"], s["kind"]))})
    ax.plot(x, x, "k:", lw=0.8)
    ax.set(xlabel="loss x", ylabel="retained loss $R^*(x)$", title="Figure 3: optimal retained loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "exp4_fig3.png", dpi=130)
    plt.close(fig)
    return pd.DataFrame(rows)


def plot_sweeps(out: Path, f4a, f4b, f5a, f5b, f6a, f6b) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    specs = [(f4a, "lambda_Q", "Fig. 4(a)"), (f4b, "lambda_Q", "Fig. 4(b)"), (f5a, "alpha", "Fig. 5(a) $\\lambda_Q$=1.2"),
             (f5b, "alpha", "Fig. 5(b) $\\lambda_Q$=0.8"), (f6a, "theta", "Fig. 6(a) $\\lambda_Q$=1.2"), (f6b, "theta", "Fig. 6(b) $\\lambda_Q$=0.8")]
    for ax, (df, key, title) in zip(axes.ravel(), specs):
        ax.plot(df[key], df["reported_d"] if df["kind"].iloc[0] == "U" else df["d_star"], "o-", label="d (this replication)")
        if "paper_d" in df:
            ax.plot(df[key], df["paper_d"], "x--", label="d (paper)")
        if df["kind"].iloc[0] == "W":
            ax.plot(df[key], df["m_star"], "s-", label="m (this replication)")
            if "paper_m" in df:
                ax.plot(df[key], df["paper_m"], "x--", label="m (paper)")
        ax.set(title=title, xlabel=key, ylabel="contract parameter")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "exp4_sweeps.png", dpi=130)
    plt.close(fig)


def main() -> None:
    out = Path(C.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    a, th = C.EXP4_ALPHA, C.EXP4_THETA
    P = Exponential(C.EXP4_LAMBDA_P)

    base = []
    for lq in C.EXP4_LAMBDA_Q_FIG3:
        s = solve(lq, a, th, stop_loss=lq <= C.EXP4_LAMBDA_P)
        s["paper_d"], s["paper_m"] = C.EXP4_PAPER_FIG3[lq][0], C.EXP4_PAPER_FIG3[lq][1] or np.nan
        s["perturbation_min_gain"] = perturbation_test(lq, a, th, s)
        s["direct_value"] = contract_value(lq, a, th, s["kind"], s["d_star"], s["m_star"])
        s["mc_value"] = mc_value(lq, a, th, s, C.EXP4_MC_SAMPLES_RUN, C.SEED + C.EXP4_MC_SEED_OFFSET)
        s["mc_abs_err"] = abs(s["mc_value"] - s["direct_value"])
        base.append(s)
    base = pd.DataFrame(base)
    base.to_csv(out / "exp4_baseline.csv", index=False)

    Q12 = Exponential(1.2)
    ex = duet_expectile(P, Q12, a)
    r_ex = float(Q12.sf(ex) / P.sf(ex))
    t = np.linspace(0, ex, 1000)
    dom = {"duet_expectile_lambdaQ_1.2": ex, "paper_duet_expectile": C.EXP4_PAPER_EX, "r_at_expectile": r_ex,
           "paper_r_at_expectile": C.EXP4_PAPER_R_EX, "threshold_(1-alpha)/alpha": (1 - a) / a,
           "min_r_on_[0,Ex]": float((Q12.sf(t) / P.sf(t)).min()),
           "local_dominance_holds": bool((Q12.sf(t) / P.sf(t)).min() >= (1 - a) / a)}
    pd.DataFrame([dom]).to_csv(out / "exp4_dominance.csv", index=False)

    f4a = attach_paper(pd.DataFrame([solve(l, a, th) for l in C.EXP4_LAMBDA_Q_FIG4A]), "lambda_Q", C.EXP4_PAPER_FIG4A, True)
    f4a["paper_text_d"] = [C.EXP4_PAPER_FIG4A_TEXT.get(l, (np.nan,))[0] for l in f4a["lambda_Q"]]
    f4a["paper_text_m"] = [C.EXP4_PAPER_FIG4A_TEXT.get(l, (np.nan, np.nan))[1] for l in f4a["lambda_Q"]]
    f4b = attach_paper(pd.DataFrame([solve(l, a, th, stop_loss=True) for l in C.EXP4_LAMBDA_Q_FIG4B]), "lambda_Q", C.EXP4_PAPER_FIG4B, False)
    f5a = attach_paper(pd.DataFrame([solve(C.EXP4_LAMBDA_Q_FIG5A, x, th) for x in C.EXP4_ALPHAS]), "alpha", C.EXP4_PAPER_FIG5A, True)
    f5b = attach_paper(pd.DataFrame([solve(C.EXP4_LAMBDA_Q_FIG5B, x, th) for x in C.EXP4_ALPHAS]), "alpha", C.EXP4_PAPER_FIG5B, False)
    f6a = attach_paper(pd.DataFrame([solve(C.EXP4_LAMBDA_Q_FIG6A, a, x) for x in C.EXP4_THETAS_FIG6A]), "theta", C.EXP4_PAPER_FIG6A, True)
    f6b = attach_paper(pd.DataFrame([solve(C.EXP4_LAMBDA_Q_FIG6B, a, x) for x in C.EXP4_THETAS_FIG6B]), "theta", C.EXP4_PAPER_FIG6B, False)
    for name, df in (("fig4a", f4a), ("fig4b", f4b), ("fig5a", f5a), ("fig5b", f5b), ("fig6a", f6a), ("fig6b", f6b)):
        df.to_csv(out / f"exp4_{name}.csv", index=False)
    fig3 = plot_fig3(out)
    fig3.to_csv(out / "exp4_fig3_table.csv", index=False)
    plot_sweeps(out, f4a, f4b, f5a, f5b, f6a, f6b)

    def mono(s: pd.Series, inc: bool) -> bool:
        d = np.diff(s.to_numpy())
        return bool(np.all(d >= -1e-12) if inc else np.all(d <= 1e-12))

    summary = {
        "ex_abs_diff": abs(ex - C.EXP4_PAPER_EX), "r_ex_abs_diff": abs(r_ex - C.EXP4_PAPER_R_EX),
        "baseline_max_abs_diff_d": float(base["abs_diff_d"].max()) if "abs_diff_d" in base else float((base["reported_d"] - base["paper_d"]).abs().max()),
        "baseline_perturbation_min_gain": float(base["perturbation_min_gain"].min()),
        "baseline_mc_max_abs_err": float(base["mc_abs_err"].max()),
        "fig3_lambda_1.2_d": float(base.loc[0, "d_star"]), "fig3_lambda_1.2_m": float(base.loc[0, "m_star"]),
        "fig4a_d_increasing": mono(f4a["d_star"], True), "fig4a_m_decreasing": mono(f4a["m_star"], False),
        "fig4a_max_abs_diff_d_vs_table": float(f4a["abs_diff_d"].max()), "fig4a_max_abs_diff_m_vs_table": float(f4a["abs_diff_m"].max()),
        "fig4a_endpoint_d_lambda1": float(f4a.loc[0, "d_star"]), "fig4a_endpoint_m_lambda1": float(f4a.loc[0, "m_star"]),
        "fig4a_endpoint_d_lambda2": float(f4a.loc[5, "d_star"]), "fig4a_endpoint_m_lambda2": float(f4a.loc[5, "m_star"]),
        "fig4b_d_increasing": mono(f4b["reported_d"], True), "fig4b_max_abs_diff_d": float(f4b["abs_diff_d"].max()),
        "fig5a_d_decreasing": mono(f5a["d_star"], False), "fig5a_m_increasing": mono(f5a["m_star"], True),
        "fig5a_max_abs_diff_d": float(f5a["abs_diff_d"].max()), "fig5a_max_abs_diff_m": float(f5a["abs_diff_m"].max()),
        "fig5b_d_decreasing": mono(f5b["reported_d"], False), "fig5b_max_abs_diff_d": float(f5b["abs_diff_d"].max()),
        "fig6a_d_increasing": mono(f6a["d_star"], True), "fig6a_m_decreasing": mono(f6a["m_star"], False),
        "fig6a_max_abs_diff_d": float(f6a["abs_diff_d"].max()), "fig6a_max_abs_diff_m": float(f6a["abs_diff_m"].max()),
        "fig6b_d_increasing": mono(f6b["reported_d"], True), "fig6b_max_abs_diff_d": float(f6b["abs_diff_d"].max()),
    }
    pd.DataFrame([summary]).to_csv(out / "exp4_summary.csv", index=False)
    pd.set_option("display.width", 250)
    for name, df in (("baseline", base), ("fig4a", f4a), ("fig4b", f4b), ("fig5a", f5a), ("fig5b", f5b), ("fig6a", f6a), ("fig6b", f6b)):
        print(name)
        print(df.drop(columns=[c for c in ("kind", "insurance", "duet_expectile") if c in df]).round(4).to_string())
    print(dom)
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
