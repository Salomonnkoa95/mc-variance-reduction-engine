"""
mc-variance-reduction-engine · main.py

1) Tableau comparatif des 3 estimateurs (asiatique arithmétique) pour N = 100 000
2) Greeks du Call européen par différences finies + CRN, comparés à Black-Scholes
3) Convergence de l'erreur standard en échelle log-log -> assets/convergence_analysis.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'affichage écran : on sauvegarde seulement le PNG
import matplotlib.pyplot as plt
import numpy as np

from src.mc_engine import MarketParams, MonteCarloEngine

METHODS = {
    "standard": "Standard MC",
    "antithetic": "Antithetic MC",
    "control_variate": "Control Variate MC",
}


def print_comparison_table(results: dict) -> None:
    header = f"{'Méthode':<20}{'Prix':>10}{'Erreur std':>13}{'Largeur IC95':>15}{'Facteur VR':>13}"
    print(header)
    print("-" * len(header))
    for key, label in METHODS.items():
        r = results[key]
        print(
            f"{label:<20}{r['price']:>10.4f}{r['std_error']:>13.5f}"
            f"{r['ci_95_width']:>15.5f}{r['variance_reduction_factor']:>13.2f}"
        )


def print_greeks(mc: dict, exact: dict) -> None:
    header = f"{'Greek':<8}{'MC + CRN':>12}{'Black-Scholes':>16}{'Écart':>12}"
    print(header)
    print("-" * len(header))
    for g in ("delta", "gamma", "vega"):
        print(f"{g.capitalize():<8}{mc[g]:>12.5f}{exact[g]:>16.5f}{mc[g] - exact[g]:>12.5f}")


def plot_convergence(params: MarketParams, sample_sizes: list, out_path: Path) -> None:
    engine = MonteCarloEngine(params, seed=42)
    errors = {key: [] for key in METHODS}

    for n in sample_sizes:
        res = engine.price_asian_arithmetic_call(n_paths=n)
        for key in METHODS:
            errors[key].append(res[key]["std_error"])

    n_arr = np.array(sample_sizes, dtype=float)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for key, label in METHODS.items():
        ax.loglog(n_arr, errors[key], marker="o", label=label)

    # Droite de référence de pente -1/2, calée sur le premier point du MC standard
    ref = errors["standard"][0] * np.sqrt(n_arr[0] / n_arr)
    ax.loglog(n_arr, ref, "k--", linewidth=1, label=r"Référence $\propto N^{-1/2}$")

    ax.set_xlabel("Nombre de trajectoires N")
    ax.set_ylabel("Erreur standard")
    ax.set_title("Convergence Monte Carlo — Call asiatique arithmétique")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    params = MarketParams(S0=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)
    engine = MonteCarloEngine(params, seed=42)

    print("\n=== Call asiatique arithmétique — N = 100 000 ===")
    print_comparison_table(engine.price_asian_arithmetic_call(n_paths=100_000))

    print("\n=== Greeks du Call européen (différences finies + CRN) ===")
    print_greeks(engine.compute_greeks_crn(n_paths=100_000), engine.black_scholes_greeks())

    sample_sizes = [1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000]
    out = Path("assets/convergence_analysis.png")
    plot_convergence(params, sample_sizes, out)
    print(f"\nGraphique sauvegardé : {out}")


if __name__ == "__main__":
    main()
