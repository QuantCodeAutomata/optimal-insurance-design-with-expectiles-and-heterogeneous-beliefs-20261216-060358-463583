"""Experiment 1: numerical validation of the variational representation of expectiles (Proposition 2.1).

Checks, for each synthetic law and level alpha: the balance-equation expectile (Eq. 2.2) equals the
minimum of the scalar variational problems (2.3)/(2.4), the infimum is attained at d = Ex_alpha(X),
the loading identities (2.5)/(A.1) hold, the infimum may be restricted to d >= 0, and the
expectile is increasing in alpha and crosses E[X] at alpha = 1/2.

Run from the repository root:  python -m exp.exp1_variational [--full]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import make_rng, sample_law
from src import config as C
from src import distributions as D
from src.expectile import beta_of, expectile, loading_identity_residuals, variational_min, variational_objective


def build_law(spec: tuple) -> D.Law:
    """Instantiate a law from a (class name, constructor args) config entry."""
    name, args = spec
    return getattr(D, name)(*args)


def check_pair(law: D.Law, alpha: float, n_grid: int) -> dict:
    """All Proposition 2.1 checks for one (law, alpha) pair using exact partial moments."""
    t = expectile(law, alpha)
    v_min, d_arg = variational_min(law, alpha, n_grid)
    res = loading_identity_residuals(law, alpha)
    neg = np.linspace(-1.0, -1e-9, 201)
    # For X >= 0 and d < 0: E[(X-d)_+] = E[X] - d and E[(d-X)_+] = 0, so V(d) follows in closed form.
    v_neg = np.maximum(law.mean + beta_of(alpha) * (law.mean - neg), neg) if alpha >= 0.5 else np.maximum(law.mean, neg)
    row = {
        "alpha": alpha, "expectile": t, "mean": law.mean, "variational_min": v_min, "argmin_d": d_arg,
        "abs_err_value": abs(v_min - t), "rel_err_value": abs(v_min - t) / max(abs(t), 1e-300),
        "abs_err_attained": abs(float(variational_objective(law, alpha, t)) - t),
        "abs_err_argmin": abs(d_arg - t),
        "balance_residual": alpha * float(law.upper(t)) - (1 - alpha) * float(law.lower(t)),
        "eq_2_5_residual": res.get("eq_2_5", np.nan), "eq_A_1_residual": res.get("eq_A_1", np.nan),
        "nonneg_restriction_ok": bool(np.min(v_neg) >= v_min - 1e-12),
    }
    return row


def monte_carlo_row(name: str, law: D.Law, alphas: list[float], n: int, rng: np.random.Generator) -> list[dict]:
    """Same checks on the empirical law of n draws, plus the gap to the exact expectile."""
    emp = D.Empirical(sample_law(law, n, rng))
    rows = []
    for a in alphas:
        r = check_pair(emp, a, C.EXP1_GRID_POINTS)
        r.update(law=name, n=n, exact_expectile=expectile(law, a), mc_error_vs_exact=abs(r["expectile"] - expectile(law, a)))
        rows.append(r)
    return rows


def monotonicity_row(name: str, law: D.Law, alphas: list[float]) -> dict:
    """Ex_alpha increasing in alpha; Ex > E[X] for alpha > 1/2 and < E[X] for alpha < 1/2 (non-degenerate X)."""
    ex = np.array([expectile(law, a) for a in alphas])
    degenerate = law.ess_sup == law.mean
    above = [e > law.mean for a, e in zip(alphas, ex) if a > 0.5]
    below = [e < law.mean for a, e in zip(alphas, ex) if a < 0.5]
    mid = [abs(e - law.mean) for a, e in zip(alphas, ex) if a == 0.5]
    return {"law": name, "increasing_in_alpha": bool(np.all(np.diff(ex) > 0) if not degenerate else np.allclose(ex, law.mean)),
            "above_mean_for_alpha_gt_half": bool(all(above)) if not degenerate else True,
            "below_mean_for_alpha_lt_half": bool(all(below)) if not degenerate else True,
            "abs_dev_from_mean_at_half": mid[0] if mid else np.nan, "degenerate": degenerate}


def plot_variational(law: D.Law, name: str, path: Path) -> None:
    """V(d) for several alpha with the expectile marked (static figure)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    d = np.linspace(0.0, 4.0 * law.mean, 400)
    for a in (0.1, 0.3, 0.7, 0.9):
        line, = axes[0].plot(d, variational_objective(law, a, d), label=f"alpha={a}")
        t = expectile(law, a)
        axes[0].plot([t], [t], "o", color=line.get_color())
    axes[0].set(title=f"V(d), {name} (dots: Ex_alpha)", xlabel="d", ylabel="V(d)")
    axes[0].legend()
    al = np.linspace(0.02, 0.98, 97)
    axes[1].plot(al, [expectile(law, a) for a in al])
    axes[1].axhline(law.mean, color="grey", ls="--", label="E[X]")
    axes[1].set(title=f"Ex_alpha(X), {name}", xlabel="alpha", ylabel="expectile")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(full: bool = False) -> None:
    out = Path(C.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    n_mc = C.EXP1_MC_SAMPLES_PAPER if full else C.EXP1_MC_SAMPLES_RUN
    rng = make_rng(C.SEED)
    rows, mc_rows, mono = [], [], []
    for name, spec in C.EXP1_LAWS.items():
        law = build_law(spec)
        for a in C.EXP1_ALPHAS:
            r = check_pair(law, a, C.EXP1_GRID_POINTS)
            r["law"] = name
            rows.append(r)
        mono.append(monotonicity_row(name, law, C.EXP1_ALPHAS))
        if not isinstance(law, D.Discrete) or len(law.values) > 1:
            mc_rows += monte_carlo_row(name, law, [0.1, 0.5, 0.9], n_mc, rng)
    df = pd.DataFrame(rows)
    mc = pd.DataFrame(mc_rows)
    mono_df = pd.DataFrame(mono)
    df.to_csv(out / "exp1_pairs.csv", index=False)
    mc.to_csv(out / "exp1_monte_carlo.csv", index=False)
    mono_df.to_csv(out / "exp1_monotonicity.csv", index=False)
    nondeg = df[(df["law"] != "Constant(2)")]
    strict = nondeg[nondeg["alpha"] != 0.5]
    summary = pd.DataFrame([{
        "n_pairs": len(df),
        "max_abs_err_value": df["abs_err_value"].max(), "max_rel_err_value": df["rel_err_value"].max(),
        "max_abs_err_attained": df["abs_err_attained"].max(),
        "max_abs_err_argmin_unique": strict["abs_err_argmin"].max(),
        "max_abs_balance_residual": df["balance_residual"].abs().max(),
        "max_abs_eq_2_5": df["eq_2_5_residual"].abs().max(), "max_abs_eq_A_1": df["eq_A_1_residual"].abs().max(),
        "all_nonneg_restriction_ok": bool(df["nonneg_restriction_ok"].all()),
        "mc_max_rel_err_value_empirical_law": mc["rel_err_value"].max(),
        "mc_max_abs_error_vs_exact": mc["mc_error_vs_exact"].max(), "mc_samples": n_mc,
        "all_monotonicity_ok": bool(mono_df[["increasing_in_alpha", "above_mean_for_alpha_gt_half", "below_mean_for_alpha_lt_half"]].all().all()),
    }])
    summary.to_csv(out / "exp1_summary.csv", index=False)
    plot_variational(build_law(C.EXP1_LAWS["Exponential(1.5)"]), "Exponential(1.5)", out / "exp1_variational.png")
    print(summary.T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper-level (full) configuration")
    main(ap.parse_args().full)
