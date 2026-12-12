# Mark 0 — Viabilité non-ergodique et prédiction des liquidations sur Aave (v2 & v3)

Étude empirique reproductible évaluant, sous protocole strict anti-*p-hacking*, la prédiction des liquidations à horizon 72h sur **Aave Ethereum** (18,04 millions d'observations emprunteur-jour, > 83 000 liquidations).

## Synthèse des résultats

L'étude comporte deux volets séquentiels pré-enregistrés :
1. **Mark 0 v1 (Aave v2, Walk-Forward 2021–2024) :** Test d'un modèle couplant premier passage Student-$t$, charge allostatique ($A_{i,t}$) et cascade endogène.
2. **Mark 0.2 (Aave v3, Réplication vierge hors-protocole 2023–2026) :** Entraînement gelé sur Aave v2 complet (8,45 M obs., 42 299 liquidations) et évaluation unique sur Aave v3 (9,59 M obs., 41 329 liquidations) avec variables découplées ($\ln HF$, volatilité nette du bilan $\hat{\sigma}_{\text{net}}$, charge allostatique $\ln(1 + A_{i,t})$).

### Résultats Mark 0.2 — Test vierge sur Aave v3 (Bootstrap par blocs de 7 jours, $B = 500$)

| Modèle | Variables | PR-AUC (v3) | Brier Score | $\Delta$ PR-AUC vs M0 | $p$-value (vs M0) | $p$-value (vs M1) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **M0 — Baseline 1** | $\ln(HF)$ seul | `0.022551` | `0.004278` | Référence | — | — |
| **M1 — Baseline 2** | $\ln(HF) + \hat{\sigma}_{\text{net}}$ | **`0.042548`** | `0.004286` | **+88,68 %** | **`0.0020`** | — |
| **M2 — Allostasie** | $\ln(HF) + \ln(1 + A_{i,t})$ | `0.022084` | `0.004278` | -2,07 % | `1.0000` | — |
| **M3 — Complet découplé** | $\ln(HF) + \hat{\sigma}_{\text{net}} + \ln(1 + A_{i,t})$ | `0.039281` | `0.004286` | +74,19 % *(-7,68 % vs M1)* | `0.0020` | `1.0000` |

* **Verdict binaire pré-enregistré (Mark 0.2) : FALSIFIÉ** sur la charge allostatique $A_{i,t}$ (critère : M3 > M0 et M3 > M1 au seuil $p < 0{,}01$).
* **Résultat positif majeur hors-protocole :** Le découplage de la solvabilité instantanée ($\ln HF$) et de la volatilité nette du bilan ($\hat{\sigma}_{\text{net}}$) améliore la PR-AUC de **+88,68 %** sur un protocole jamais vu à l'entraînement (`IC95% [+0.0089, +0.0329]`, $p = 0{,}0020$).

### Rappel Mark 0 v1 — Aave v2 (Test gelé 2023–2024, 2,00 M obs., 2 228 liquidations)

| Modèle | PR-AUC (v2) | Brier Score | Verdict |
| :--- | :---: | :---: | :--- |
| Baseline 1 ($HF$ statique) | `0.00227` | `0.001127` | Référence |
| $HF$ + Charge allostatique ($A_{i,t}$) | `0.00285` (+25,6 %) | `0.001127` | Non significatif ($p = 0{,}110$) |
| Mark 0 v1 (Complet, ratio $\ln(HF)/\hat{\sigma}$ + cascade) | `0.00185` (-18,5 %) | — | Falsifié ($p = 0{,}970$) |

---

## Enseignements clés

1. **Pourquoi le proxy on-chain de charge allostatique ($A_{i,t}$) échoue sur Aave v3 :** Le gain de +25,6 % observé sur Aave v2 ($p = 0{,}110$) ne généralise pas. Sur Aave v3, compter les réinjections de collatéral ou remboursements sous $HF < 1{,}25$ agrège deux populations opposées : des emprunteurs contraints en voie d'épuisement et des **automates de gestion active** (bots / coffres type DeFi Saver) qui défendent mécaniquement leur position et subissent moins de liquidations que les comptes passifs.
2. **Pourquoi la volatilité nette découplée transfère massivement (+88,7 %) :** La dégradation constatée en v1 provenait du ratio rigide $\ln(HF)/\hat{\sigma}$ en régime calme, non de la volatilité elle-même. Traitée séparément, l'exposition nette du bilan à la volatilité (incluant positions *long*, *short* et couvertes) corrige l'aveuglement du *Health Factor* statique au risque de trajectoire.
3. **Discipline anti-*p-hacking* :** Les paramètres structurels ($\tau = 14\text{ j}$, $h_0 = 1{,}25$) et les poids de la régression ont été figés sur Aave v2 avant toute exécution sur Aave v3. Aucune retouche n'a été effectuée après lecture des scores v3.

---

## Architecture du dépôt

```text
living_market/
├── src/
│   ├── 01_fetch_prices.py          # Prix horaires Binance (ETH/BTC, 2021–2024)
│   ├── 01b_fetch_aave.py           # Extraction logs Aave v2 (HyperSync)
│   ├── 02_decode_aave.py           # Décodage ABI Aave v2 (5 actifs majeurs)
│   ├── 03_build_panel.py           # Replay chronologique Numba -> panel v2
│   ├── 04_evaluate_mark0.py        # Évaluation v1 (baselines + premier passage)
│   ├── 05_mark0_full_bootstrap.py  # Évaluation v1 complète + bootstrap 7j
│   ├── 06_generate_figures.py      # Génération figures v1 (PNG/PDF)
│   ├── 07_fetch_aave_v3.py         # Extraction par tranches Aave v3 (HyperSync)
│   ├── 08_decode_and_panel_v3.py   # Prix 2023–2026, décodage v3 & replay Numba
│   └── 09_evaluate_mark02_v3.py    # Test vierge Mark 0.2 (train v2 -> test v3)
├── figures/                        # Courbes PR et ablations bootstrap
├── results/
│   ├── metrics_summary.csv         # Résultats Mark 0 v1 (Aave v2)
│   └── mark02_v3_metrics.csv       # Résultats Mark 0.2 (Aave v3)
└── requirements.txt