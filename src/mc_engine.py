"""
mc-variance-reduction-engine · src/mc_engine.py

Épreuve 1.1 : MarketParams, MonteCarloEngine, black_scholes_call, _simulate_paths
Épreuve 1.2 : price_asian_arithmetic_call (Standard / Antithetic / Control Variate)
Épreuve 1.3 : compute_greeks_crn (différences finies centrées + nombres aléatoires communs)
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Épreuve 1.1 (socle nécessaire pour faire tourner l'épreuve 1.2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MarketParams:
    S0: float
    K: float
    T: float
    r: float
    sigma: float


class MonteCarloEngine:
    def __init__(self, params: MarketParams, seed: int = 42) -> None:
        self.params = params
        self.rng = np.random.default_rng(seed)

    def black_scholes_call(self) -> float:
        p = self.params
        d1 = (np.log(p.S0 / p.K) + (p.r + 0.5 * p.sigma**2) * p.T) / (p.sigma * np.sqrt(p.T))
        d2 = d1 - p.sigma * np.sqrt(p.T)
        return float(p.S0 * norm.cdf(d1) - p.K * np.exp(-p.r * p.T) * norm.cdf(d2))

    def _paths_from_normals(self, z: np.ndarray, S0: float, sigma: float) -> np.ndarray:
        """Construit les trajectoires à partir d'une matrice gaussienne Z déjà tirée.
        S0 et sigma sont passés en argument pour pouvoir les perturber (Greeks)."""
        p = self.params
        dt = p.T / z.shape[1]
        log_increments = (p.r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
        log_paths = np.cumsum(log_increments, axis=1)
        log_paths = np.hstack([np.zeros((z.shape[0], 1)), log_paths])  # colonne 0 : ln(S0/S0) = 0
        return S0 * np.exp(log_paths)

    def _simulate_paths(self, n_paths: int, n_steps: int, antithetic: bool = False) -> np.ndarray:
        if antithetic:
            z_half = self.rng.standard_normal((n_paths // 2, n_steps))
            z = np.vstack([z_half, -z_half])          # lignes i et i + N/2 sont jumelles
        else:
            z = self.rng.standard_normal((n_paths, n_steps))
        return self._paths_from_normals(z, self.params.S0, self.params.sigma)

    def black_scholes_greeks(self) -> Dict[str, float]:
        """Greeks exacts du Call européen (référence pour valider compute_greeks_crn)."""
        p = self.params
        sqrt_T = np.sqrt(p.T)
        d1 = (np.log(p.S0 / p.K) + (p.r + 0.5 * p.sigma**2) * p.T) / (p.sigma * sqrt_T)
        return {
            "delta": float(norm.cdf(d1)),
            "gamma": float(norm.pdf(d1) / (p.S0 * p.sigma * sqrt_T)),
            "vega": float(p.S0 * norm.pdf(d1) * sqrt_T),
        }


    # -----------------------------------------------------------------------
    # Épreuve 1.2 — Option asiatique arithmétique & réduction de variance
    # -----------------------------------------------------------------------
    def price_asian_arithmetic_call(
        self, n_paths: int = 100_000, n_steps: int = 252
    ) -> Dict[str, Dict[str, float]]:
        p = self.params
        discount = np.exp(-p.r * p.T)
        z_975 = norm.ppf(0.975)                       # ≈ 1.96

        def summarize(price: float, std_error: float, se_ref: float) -> Dict[str, float]:
            return {
                "price": float(price),
                "std_error": float(std_error),
                "ci_95_width": float(2.0 * z_975 * std_error),        # largeur totale de l'IC
                "variance_reduction_factor": float((se_ref / std_error) ** 2),
            }

        # ---------- 1) Standard MC -------------------------------------------
        paths = self._simulate_paths(n_paths, n_steps, antithetic=False)
        Y = discount * np.maximum(paths[:, 1:].mean(axis=1) - p.K, 0.0)   # on exclut t0
        N = Y.shape[0]

        price_std = Y.mean()
        se_std = Y.std(ddof=1) / np.sqrt(N)

        # ---------- 2) Antithetic MC -----------------------------------------
        paths_anti = self._simulate_paths(n_paths, n_steps, antithetic=True)
        Y_anti = discount * np.maximum(paths_anti[:, 1:].mean(axis=1) - p.K, 0.0)
        n_half = Y_anti.shape[0] // 2

        # Piège éliminatoire : on travaille sur les N/2 moyennes de paires, pas sur Y_anti
        pair_means = 0.5 * (Y_anti[:n_half] + Y_anti[n_half:])
        price_anti = pair_means.mean()
        se_anti = pair_means.std(ddof=1) / np.sqrt(n_half)

        # ---------- 3) Control Variate MC (mêmes trajectoires que Standard) ---
        X = discount * np.maximum(paths[:, -1] - p.K, 0.0)   # Call européen sur S_T
        EX = self.black_scholes_call()                       # espérance exacte connue

        beta = np.cov(Y, X, ddof=1)[0, 1] / X.var(ddof=1)    # β* = Cov(Y,X) / Var(X)
        Y_cv = Y - beta * (X - EX)

        price_cv = Y_cv.mean()
        se_cv = Y_cv.std(ddof=1) / np.sqrt(N)

        return {
            "standard": summarize(price_std, se_std, se_std),
            "antithetic": summarize(price_anti, se_anti, se_std),
            "control_variate": summarize(price_cv, se_cv, se_std),
        }

    # -----------------------------------------------------------------------
    # Épreuve 1.3 — Greeks par différences finies centrées + CRN
    # -----------------------------------------------------------------------
    def compute_greeks_crn(
        self, n_paths: int = 100_000, n_steps: int = 252, eps: float = 1e-3
    ) -> Dict[str, float]:
        """Delta, Gamma, Vega du Call européen.
        h_S = eps * S0 (choc relatif sur le spot), h_sigma = eps (choc absolu sur la vol)."""
        p = self.params
        discount = np.exp(-p.r * p.T)

        # CRN : UNE seule matrice gaussienne, réutilisée pour tous les prix perturbés
        z = self.rng.standard_normal((n_paths, n_steps))

        def price(S0: float, sigma: float) -> float:
            S_T = self._paths_from_normals(z, S0, sigma)[:, -1]
            return float(discount * np.maximum(S_T - p.K, 0.0).mean())

        h_S = eps * p.S0
        h_sig = eps

        v_0 = price(p.S0, p.sigma)
        v_up = price(p.S0 + h_S, p.sigma)
        v_down = price(p.S0 - h_S, p.sigma)
        v_vol_up = price(p.S0, p.sigma + h_sig)
        v_vol_down = price(p.S0, p.sigma - h_sig)

        return {
            "delta": (v_up - v_down) / (2.0 * h_S),
            "gamma": (v_up - 2.0 * v_0 + v_down) / h_S**2,
            "vega": (v_vol_up - v_vol_down) / (2.0 * h_sig),
        }


if __name__ == "__main__":
    params = MarketParams(S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)
    engine = MonteCarloEngine(params, seed=42)
    for name, res in engine.price_asian_arithmetic_call().items():
        print(f"{name:16s}", {k: round(v, 5) for k, v in res.items()})
