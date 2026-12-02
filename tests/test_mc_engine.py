"""Tests unitaires du moteur Monte Carlo. Lancer avec : python -m pytest -q"""

import ast
import inspect
import textwrap

import numpy as np
import pytest

from src.mc_engine import MarketParams, MonteCarloEngine

PARAMS = MarketParams(S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)


@pytest.fixture
def engine() -> MonteCarloEngine:
    return MonteCarloEngine(PARAMS, seed=123)


# --------------------------------------------------------------------- 1.1
def test_market_params_is_frozen():
    with pytest.raises(Exception):
        PARAMS.S0 = 120.0


def test_black_scholes_reference_value(engine):
    # Valeur de référence classique : S0 = K = 100, T = 1, r = 5 %, sigma = 20 %
    assert engine.black_scholes_call() == pytest.approx(10.4506, abs=1e-4)


def test_paths_shape_and_first_column(engine):
    paths = engine._simulate_paths(n_paths=1_000, n_steps=12)
    assert paths.shape == (1_000, 13)
    assert np.all(paths[:, 0] == PARAMS.S0)
    assert np.all(paths > 0)


def test_antithetic_paths_are_mirrored(engine):
    n_steps = 10
    paths = engine._simulate_paths(n_paths=1_000, n_steps=n_steps, antithetic=True)
    half = paths.shape[0] // 2
    t = np.linspace(0.0, PARAMS.T, n_steps + 1)
    drift = (PARAMS.r - 0.5 * PARAMS.sigma**2) * t
    # ln(S/S0) de deux jumelles = 2 * drift (les termes en Z et -Z s'annulent)
    log_sum = np.log(paths[:half] / PARAMS.S0) + np.log(paths[half:] / PARAMS.S0)
    np.testing.assert_allclose(log_sum, np.broadcast_to(2 * drift, log_sum.shape), atol=1e-10)


def test_antithetic_odd_number_of_paths(engine):
    paths = engine._simulate_paths(n_paths=1_001, n_steps=5, antithetic=True)
    assert paths.shape == (1_000, 6)


def test_mc_european_matches_black_scholes(engine):
    paths = engine._simulate_paths(n_paths=200_000, n_steps=4)
    payoff = np.exp(-PARAMS.r * PARAMS.T) * np.maximum(paths[:, -1] - PARAMS.K, 0.0)
    se = payoff.std(ddof=1) / np.sqrt(payoff.size)
    assert abs(payoff.mean() - engine.black_scholes_call()) < 4 * se


def test_no_python_loops_in_path_simulation():
    # Contrainte éliminatoire de l'épreuve 1.1
    for method in (MonteCarloEngine._simulate_paths, MonteCarloEngine._paths_from_normals):
        tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
        assert not any(isinstance(node, (ast.For, ast.While)) for node in ast.walk(tree))


# --------------------------------------------------------------------- 1.2
def test_asian_estimators(engine):
    res = engine.price_asian_arithmetic_call(n_paths=50_000, n_steps=50)
    assert set(res) == {"standard", "antithetic", "control_variate"}

    std, anti, cv = res["standard"], res["antithetic"], res["control_variate"]
    for r in res.values():
        assert set(r) == {"price", "std_error", "ci_95_width", "variance_reduction_factor"}
        assert r["ci_95_width"] == pytest.approx(2 * 1.959964 * r["std_error"], rel=1e-5)

    # Les trois estimateurs visent le même prix
    for r in (anti, cv):
        tol = 4 * np.hypot(std["std_error"], r["std_error"])
        assert abs(r["price"] - std["price"]) < tol

    # Réduction de variance effective
    assert std["variance_reduction_factor"] == pytest.approx(1.0)
    assert anti["variance_reduction_factor"] > 1.5
    assert cv["variance_reduction_factor"] > 2.5


def test_asian_cheaper_than_european(engine):
    # La moyenne lisse la volatilité : l'asiatique vaut moins que l'européen
    res = engine.price_asian_arithmetic_call(n_paths=20_000, n_steps=50)
    assert res["standard"]["price"] < engine.black_scholes_call()


# --------------------------------------------------------------------- 1.3
def test_greeks_crn_match_black_scholes(engine):
    mc = engine.compute_greeks_crn(n_paths=200_000, n_steps=4)
    exact = engine.black_scholes_greeks()
    assert mc["delta"] == pytest.approx(exact["delta"], abs=0.01)
    assert mc["gamma"] == pytest.approx(exact["gamma"], abs=0.005)
    assert mc["vega"] == pytest.approx(exact["vega"], abs=1.5)


def test_crn_reduces_delta_variance():
    # Même seed pour les deux estimateurs : CRN vs tirages indépendants
    h, n, n_rep = 0.1, 20_000, 30
    disc = np.exp(-PARAMS.r * PARAMS.T)
    rng = np.random.default_rng(7)

    def price(S0, z):
        S_T = S0 * np.exp((PARAMS.r - 0.5 * PARAMS.sigma**2) * PARAMS.T + PARAMS.sigma * np.sqrt(PARAMS.T) * z)
        return disc * np.maximum(S_T - PARAMS.K, 0.0).mean()

    z_all = rng.standard_normal((n_rep, 2, n))
    crn = [(price(100 + h, z[0]) - price(100 - h, z[0])) / (2 * h) for z in z_all]
    ind = [(price(100 + h, z[0]) - price(100 - h, z[1])) / (2 * h) for z in z_all]
    assert np.var(crn, ddof=1) < np.var(ind, ddof=1) / 100
