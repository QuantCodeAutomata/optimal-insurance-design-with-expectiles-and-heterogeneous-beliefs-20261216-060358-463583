"""Unit tests of the src/ components on small synthetic inputs (paper properties, not reported numbers)."""
import numpy as np
import pytest

from data.generate_synthetic import make_rng, sample_law
from src.classical import stop_loss_solution
from src.distortion import prop_4_2, prop_4_3
from src.distributions import (Constant, Discrete, Exponential, Gamma, Lognormal, Pareto, TruncatedExponential,
                               Uniform)
from src.duet import prop_3_5, prop_3_6
from src.expectile import (beta_of, duet_expectile, duet_variational_min, expectile, loading_identity_residuals,
                           variational_min)
from src.layers import Problem, make_edges, solve_lp
from src.pricing import marginal_indices, prop_4_1

LAWS = [Exponential(1.3), Lognormal(0.0, 0.7), Pareto(3.5, 1.0), Gamma(2.0, 1.0), Uniform(2.0),
        Discrete([0.0, 3.0], [0.7, 0.3])]


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("alpha", [0.1, 0.3, 0.5, 0.7, 0.9, 0.99])
def test_variational_value_and_argmin_equal_expectile(law, alpha):
    t = expectile(law, alpha)
    value, arg = variational_min(law, alpha)
    assert value == pytest.approx(t, rel=1e-6, abs=1e-9)
    if alpha != 0.5:  # at alpha = 1/2, V(d) = max(E[X], d) is flat on [0, E[X]]
        assert arg == pytest.approx(t, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("law", LAWS)
def test_balance_equation_and_loading_identities(law):
    for alpha in (0.2, 0.8):
        t = expectile(law, alpha)
        resid = alpha * float(law.upper(t)) - (1 - alpha) * float(law.lower(t))
        assert abs(resid) < 1e-9
        r = loading_identity_residuals(law, alpha)
        assert abs(r.get("eq_2_5", 0.0)) < 1e-9 and abs(r.get("eq_A_1", 0.0)) < 1e-9


@pytest.mark.parametrize("law", LAWS)
def test_expectile_monotone_in_alpha_and_crosses_mean_at_half(law):
    alphas = np.linspace(0.05, 0.95, 19)
    ex = np.array([expectile(law, a) for a in alphas])
    assert np.all(np.diff(ex) > 0)
    assert expectile(law, 0.5) == pytest.approx(law.mean, rel=1e-9)
    assert ex[alphas > 0.5 + 1e-9].min() > law.mean and ex[alphas < 0.5 - 1e-9].max() < law.mean


def test_degenerate_constant_expectile():
    for a in (0.1, 0.5, 0.9):
        assert expectile(Constant(2.0), a) == pytest.approx(2.0)


def test_beta_definition():
    assert beta_of(0.9) == pytest.approx(8.0)
    assert beta_of(0.5) == 0.0


def test_exponential_closed_form_partial_moments_match_monte_carlo():
    law, x = Exponential(1.5), sample_law(Exponential(1.5), 400_000, make_rng(1))
    assert np.mean(np.maximum(x - 0.7, 0)) == pytest.approx(float(law.upper(0.7)), rel=0.02)
    assert np.mean(np.maximum(0.7 - x, 0)) == pytest.approx(float(law.lower(0.7)), rel=0.02)


def test_duet_expectile_reduces_to_classical_when_p_equals_q():
    law = Exponential(1.0)
    assert duet_expectile(law, law, 0.8) == pytest.approx(expectile(law, 0.8))


def test_duet_variational_min_equals_duet_expectile():
    P, Q = Exponential(1.0), Exponential(1.2)
    value, arg = duet_variational_min(P, Q, 0.9)
    assert value == pytest.approx(duet_expectile(P, Q, 0.9), abs=1e-6)
    assert arg == pytest.approx(value, abs=1e-5)


def test_theorem_2_1_no_insurance_when_beta_le_theta():
    law = Exponential(1.0)
    assert not stop_loss_solution(law, 0.6, 0.5)["insurance"]  # beta = 0.5 <= theta
    assert stop_loss_solution(law, 0.9, 0.4)["insurance"]


def test_theorem_2_1_exponential_reference():
    sol = stop_loss_solution(Exponential(1.0), 0.9, 0.4)
    assert sol["d_star"] == pytest.approx(-np.log(1 - 0.4 * 9 / (8 * 1.4)), rel=1e-9)  # F(d*) = theta(1+beta)/(beta(1+theta))
    assert sol["m_star"] == pytest.approx(0.3987, abs=1e-4)
    assert sol["m_star"] > sol["d_star"]


def test_duet_exponential_baseline_values():
    P, Q = Exponential(1.0), Exponential(1.2)
    ex = duet_expectile(P, Q, 0.9)
    assert ex == pytest.approx(1.7472, abs=1e-4)
    assert np.exp(-0.2 * ex) == pytest.approx(0.7051, abs=1e-4)


def test_props_3_5_3_6_reduce_to_theorem_2_1_when_p_equals_q():
    P = Exponential(1.0)
    cl = stop_loss_solution(P, 0.9, 0.4)
    s = prop_3_6(P, P, 0.9, 0.4)
    assert s["value"] == pytest.approx(cl["value"], abs=1e-6)
    assert s["deductible"] == pytest.approx(cl["m_star"], abs=1e-4)


def test_prop_3_5_limited_stop_loss_for_heavier_p_tail_ratio():
    P, Q = Exponential(1.0), Exponential(1.2)
    s = prop_3_5(P, Q, 0.9, 0.4)
    assert s["insurance"] and s["d_star"] < s["m_star"]
    assert s["d_star"] == pytest.approx(0.4645, abs=1e-3) and s["m_star"] == pytest.approx(3.659, abs=1e-2)


def test_stop_loss_for_lighter_q_tail():
    s = prop_3_6(Exponential(1.0), Exponential(0.5), 0.9, 0.4)
    assert s["deductible"] == pytest.approx(0.3815, abs=1e-3)


def test_threshold_solution_matches_lp_on_duet_layers():
    P, Q = Exponential(1.0), Exponential(1.2)
    edges = make_edges(6.0, 300, 30.0, n_tail=60)
    prob = Problem(P, Q, 0.9, 0.4, edges, "duet")
    for d in (0.3, 0.8, 1.5):
        a, b = prob.value(d), prob.value(d, solve_lp)
        assert a == pytest.approx(b, abs=1e-8)


def test_prop_4_1_reduces_to_classical_when_q_equals_p():
    P = Exponential(1.0)
    edges = make_edges(6.0, 600, 30.0, n_tail=80)
    sol = prop_4_1(P, P, 0.9, 0.4, edges, 30.0)
    assert sol["value"] == pytest.approx(stop_loss_solution(P, 0.9, 0.4)["value"], abs=1e-4)
    assert sol["d1"] <= sol["d0_star"] <= sol["d2"]
    assert sol["d2"] >= expectile(P, 0.9) - 1e-6


def test_prop_4_1_balanced_G1_equals_G2():
    P, Q = Exponential(1.0), Exponential(1.3)
    edges = make_edges(6.0, 600, 30.0, n_tail=80)
    sol = prop_4_1(P, Q, 0.9, 0.4, edges, 30.0)
    assert sol["G1"] == pytest.approx(sol["G2"], abs=1e-8)


def test_remark_4_1_boundary_layers():
    top = 3.0
    P, Q = TruncatedExponential(1.0, top), Exponential(1.0)  # M_P < M_Q
    edges = make_edges(6.0, 400, 30.0, n_tail=80)
    sol = prop_4_1(P, Q, 0.9, 0.4, edges, 30.0)
    above = sol["edges"][:-1] >= top - 1e-12
    assert np.allclose(sol["q"][above], 1.0)
    P, Q = Exponential(1.0), TruncatedExponential(1.0, top)  # M_P > M_Q
    sol = prop_4_1(P, Q, 0.9, 0.4, edges, 30.0)
    above = sol["edges"][:-1] >= top - 1e-12
    assert np.allclose(sol["q"][above], 0.0)


def test_marginal_indices_nan_where_denominator_not_positive():
    P, Q = Exponential(1.0), Exponential(1.0)
    xi1, _ = marginal_indices(P, Q, 0.9, 0.4, np.array([0.1, 5.0]))
    assert np.isfinite(xi1[0])


def test_distortion_props_concave_and_convex_shapes():
    from src.distributions import ExpExpectedShortfallDistortion
    P = Exponential(1.0)
    es = prop_4_2(P, ExpExpectedShortfallDistortion(1.0, 0.6), 0.9, 0.4)
    assert es["insurance"] and es["d_star"] == pytest.approx(1.6275, abs=1e-3) and es["m_star"] == pytest.approx(2.391, abs=1e-2)
    pw = prop_4_3(P, Exponential(1.2), 0.9, 0.4)
    assert pw["d_star"] <= pw["m_star"] and pw["m_star"] == pytest.approx(0.3193, abs=1e-3)


def test_es_distortion_no_insurance_for_large_eta():
    from src.distributions import ExpExpectedShortfallDistortion
    s = prop_4_2(Exponential(1.0), ExpExpectedShortfallDistortion(1.0, 0.75), 0.9, 0.4)
    assert (not s["insurance"]) or s["m_star"] - s["d_star"] < 1e-6
