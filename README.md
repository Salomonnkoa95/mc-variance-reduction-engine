# mc-variance-reduction-engine

Moteur de pricing Monte Carlo en Python (NumPy / SciPy), **entièrement vectorisé**, pour :

- valoriser un **Call asiatique arithmétique** (pas de formule fermée) avec trois estimateurs : Monte Carlo standard, **variables antithétiques** et **variable de contrôle** ;
- calculer les **Greeks** (Delta, Gamma, Vega) par différences finies centrées avec **nombres aléatoires communs (CRN)**, validés contre Black-Scholes ;
- mesurer la **convergence** de chaque estimateur.

---

## Résultats

Paramètres : $`S_0 = K = 100`$, $`T = 1`$ an, $`r = 0{,}05`$, $`\sigma = 0{,}2`$, 252 dates d'observation, seed 42.

### Call asiatique arithmétique — $`N = 100\,000`$ trajectoires

| Estimateur | Prix | Erreur standard | Largeur IC 95 % | Facteur de réduction de variance |
|---|---:|---:|---:|---:|
| Monte Carlo standard | 5,7932 | 0,02541 | 0,0996 | 1,00 |
| Variables antithétiques | 5,7914 | 0,01748 | 0,0685 | **2,11** |
| Variable de contrôle | 5,7785 | 0,01370 | 0,0537 | **3,44** |

La variable de contrôle (Call européen) atteint la précision du Monte Carlo standard avec **3,4 fois moins de trajectoires**. La corrélation empirique entre l'asiatique et l'européen vaut $`\rho \approx 0{,}842`$, et la théorie prévoit $`1/(1-\rho^2) \approx 3{,}44`$ : exactement le facteur observé.

### Greeks du Call européen — différences finies + CRN, $`N = 100\,000`$

| Greek | Monte Carlo + CRN | Black-Scholes (exact) | Écart |
|---|---:|---:|---:|
| Delta | 0,63961 | 0,63683 | 0,00278 |
| Gamma | 0,02089 | 0,01876 | 0,00213 |
| Vega | 37,990 | 37,524 | 0,466 |

Sur 20 seeds différentes, les moyennes valent Delta = 0,6375 (± 0,0017), Gamma = 0,0189 (± 0,0012) et Vega = 37,58 (± 0,24) : l'estimateur est **sans biais** et les écarts ci-dessus sont du bruit Monte Carlo.

### Convergence

![Convergence de l'erreur standard](assets/convergence_analysis.svg)

| $`N`$ | Erreur std — standard | Erreur std — antithétique | Erreur std — contrôle |
|---:|---:|---:|---:|
| 1 000 | 0,2680 | 0,1646 | 0,1417 |
| 2 500 | 0,1601 | 0,1055 | 0,0862 |
| 5 000 | 0,1142 | 0,0790 | 0,0616 |
| 10 000 | 0,0806 | 0,0547 | 0,0435 |
| 25 000 | 0,0502 | 0,0353 | 0,0270 |
| 50 000 | 0,0360 | 0,0248 | 0,0195 |
| 100 000 | 0,0254 | 0,0175 | 0,0137 |

Les trois courbes sont parallèles à la droite de pente $`-1/2`$ : la réduction de variance ne change pas la **vitesse** de convergence (toujours $`O(N^{-1/2})`$), elle abaisse la **constante**. Multiplier $`N`$ par 100 divise bien chaque erreur standard par environ 10.

Sortie console complète : [`results/main_output.txt`](results/main_output.txt).

---

## Lancer le projet

```bash
git clone https://github.com/Salomonnkoa95/mc-variance-reduction-engine.git
cd mc-variance-reduction-engine
pip install -r requirements.txt

python main.py          # tableau comparatif, Greeks, assets/convergence_analysis.png
python -m pytest -q     # 11 tests unitaires
```

## Structure du dépôt

```
mc-variance-reduction-engine/
├── src/
│   └── mc_engine.py          # MarketParams, MonteCarloEngine
├── tests/
│   └── test_mc_engine.py     # tests unitaires (pytest)
├── assets/
│   └── convergence_analysis.svg  # graphique de convergence (main.py le génère aussi en PNG)
├── results/
│   └── main_output.txt       # sortie de main.py
├── main.py                   # benchmark complet
└── requirements.txt
```

| Méthode | Rôle |
|---|---|
| `black_scholes_call()` | Prix exact du Call européen (référence et espérance de la variable de contrôle) |
| `_simulate_paths(n_paths, n_steps, antithetic)` | Matrice des trajectoires `(n_paths, n_steps + 1)`, sans aucune boucle Python |
| `price_asian_arithmetic_call(n_paths, n_steps)` | Prix, erreur standard, IC 95 % et facteur de réduction de variance des 3 estimateurs |
| `compute_greeks_crn(n_paths, n_steps, eps)` | Delta, Gamma, Vega par différences finies centrées avec CRN |
| `black_scholes_greeks()` | Greeks exacts, pour valider `compute_greeks_crn` |

---

## Fondements mathématiques

### 1. Schéma de simulation exact

Sous la probabilité risque-neutre $`\mathbb{Q}`$, $`dS_t = r S_t\,dt + \sigma S_t\,dW_t`$. La formule d'Itô appliquée à $`f(x) = \ln x`$ donne

```math
d(\ln S_t) = \left(r - \frac{\sigma^2}{2}\right)dt + \sigma\,dW_t,
```

d'où, sur la grille $`t_k = k\,\Delta t`$ avec $`\Delta t = T/M`$ :

```math
\ln\frac{S_{t_{k+1}}}{S_{t_k}} = \left(r - \frac{\sigma^2}{2}\right)\Delta t + \sigma\sqrt{\Delta t}\,Z_k, \qquad Z_k \sim \mathcal{N}(0,1) \text{ i.i.d.}
```

Les incréments du brownien étant exactement gaussiens, ce schéma reproduit **la loi exacte** de $`(S_{t_0}, \dots, S_{t_M})`$ : l'erreur faible de discrétisation est nulle aux dates $`t_k`$, contrairement à un schéma d'Euler-Maruyama appliqué directement à $`S_t`$ (erreur en $`O(\Delta t)`$, et $`S`$ peut devenir négatif). Dans le code, les trajectoires sont construites par `np.cumsum(..., axis=1)` puis `np.hstack`, sans boucle.

### 2. Variables antithétiques

Avec $`Y_1 = g(Z)`$ et $`Y_2 = g(-Z)`$ de même variance $`\sigma_Y^2`$, l'estimateur couplé sur $`N/2`$ paires vérifie

```math
\mathrm{Var}\left(\bar{Y}_{\text{anti}}\right) = \frac{\sigma_Y^2 + \mathrm{Cov}(Y_1, Y_2)}{N}.
```

Il bat le Monte Carlo standard ($`\sigma_Y^2/N`$) dès que $`\mathrm{Cov}(Y_1, Y_2) < 0`$, ce qui est garanti si $`g`$ est **monotone**. C'est le cas ici : le payoff asiatique est croissant en chaque $`Z_k`$.

> **Point d'implémentation.** Les $`N`$ payoffs antithétiques ne sont pas indépendants. L'erreur standard est donc calculée sur les $`N/2`$ moyennes de paires $`(Y_i + \tilde{Y}_i)/2`$, divisée par $`\sqrt{N/2}`$, et non sur le vecteur concaténé de taille $`N`$.

### 3. Variable de contrôle

Soit $`Y`$ le payoff actualisé de l'asiatique et $`X = e^{-rT}\max(S_T - K, 0)`$ celui du Call européen, dont l'espérance est connue par Black-Scholes. On pose

```math
Y(\beta) = Y - \beta\,\big(X - \mathbb{E}[X]\big), \qquad \mathbb{E}[Y(\beta)] = \mathbb{E}[Y] \quad \forall \beta \in \mathbb{R}.
```

La variance $`\varphi(\beta) = \mathrm{Var}(Y) - 2\beta\,\mathrm{Cov}(Y,X) + \beta^2\,\mathrm{Var}(X)`$ est minimale en

```math
\beta^* = \frac{\mathrm{Cov}(Y,X)}{\mathrm{Var}(X)}, \qquad \mathrm{Var}\big(Y(\beta^*)\big) = (1 - \rho_{X,Y}^2)\,\mathrm{Var}(Y),
```

soit un facteur de réduction théorique de $`1/(1-\rho_{X,Y}^2)`$. $`\beta^*`$ est estimé sur l'échantillon (`ddof=1`), ce qui introduit un biais en $`O(1/N)`$, négligeable devant l'erreur statistique en $`O(N^{-1/2})`$.

### 4. Greeks par différences finies et nombres aléatoires communs

Un développement de Taylor à l'ordre 3 montre que la différence centrée a un biais en $`O(h^2)`$ :

```math
\frac{V(S_0 + h) - V(S_0 - h)}{2h} = V'(S_0) + \frac{h^2}{6}V'''(S_0) + O(h^4).
```

Avec deux tirages **indépendants**, la variance de l'estimateur explose quand $`h \to 0`$ :

```math
\mathrm{Var}(\hat{\Delta}) = \frac{\mathrm{Var}(\hat{V}_+) + \mathrm{Var}(\hat{V}_-)}{4h^2} = O\left(\frac{1}{N h^2}\right).
```

Avec les **CRN**, la même matrice $`Z`$ sert à tous les prix perturbés. Comme $`\mathrm{Var}(A - B) = \mathrm{Var}(A) + \mathrm{Var}(B) - 2\,\mathrm{Cov}(A,B)`$ et que $`\hat{V}_+`$, $`\hat{V}_-`$ sont presque parfaitement corrélés, le bruit s'annule dans la différence. Un test unitaire vérifie que la variance du Delta est divisée par plus de 100 par rapport à des tirages indépendants.

Formules utilisées, avec $`h_S = \varepsilon S_0`$ et $`h_\sigma = \varepsilon`$ ($`\varepsilon = 10^{-3}`$) :

```math
\Delta \approx \frac{V_+ - V_-}{2h_S}, \qquad
\Gamma \approx \frac{V_+ - 2V_0 + V_-}{h_S^2}, \qquad
\mathcal{V} \approx \frac{V(\sigma + h_\sigma) - V(\sigma - h_\sigma)}{2h_\sigma}.
```

---

## Choix d'implémentation

- **Vectorisation complète** : aucune boucle `for`/`while` dans la simulation (vérifié par un test qui analyse le code source).
- **Estimateurs sans biais** : tous les écarts-types et covariances empiriques utilisent `ddof=1`.
- **Moyenne asiatique** sur $`t_1, \dots, t_M`$ (`paths[:, 1:]`) : la colonne $`t_0 = S_0`$ est exclue.
- **Variable de contrôle calculée sur les mêmes trajectoires** que le Monte Carlo standard, ce qui est indispensable pour que $`X`$ et $`Y`$ soient corrélés.
- **Greeks sur le Call européen**, ce qui permet de les valider contre les formules exactes de Black-Scholes.
- **Choc relatif sur le spot** ($`h_S = \varepsilon S_0`$) : un choc absolu de $`10^{-3}`$ rendrait le Gamma inexploitable, car le payoff a un coude en $`K`$ et la variance de l'estimateur du Gamma reste en $`O(1/(Nh))`$ même avec CRN.

## Limites et pistes d'amélioration

- **Gamma bruité** : les estimateurs *pathwise* (Delta) et *likelihood ratio* (Gamma) évitent les différences finies.
- **Meilleure variable de contrôle** : l'asiatique **géométrique** a une formule fermée et une corrélation proche de 0,99 avec l'arithmétique.
- **Quasi-Monte Carlo** (suites de Sobol avec pont brownien) pour accélérer la convergence au-delà de $`O(N^{-1/2})`$.
- Extension à d'autres dynamiques (Heston, volatilité locale), où le schéma n'est plus exact.

---

## Auteur

**Salomon ATANGANA** — L3 MIASHS, parcours Mathématiques appliquées, Université Paris Nanterre
[LinkedIn](https://www.linkedin.com/in/salomonnkoa)

Licence MIT.
