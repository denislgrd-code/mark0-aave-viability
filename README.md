# Mark 0 — Non-Ergodic Viability and Liquidation Cascades on Aave v2

Empirical falsification test of a minimal non-ergodic credit-viability model (**Mark 0**) evaluated on 4 years of Ethereum on-chain lending data (**Aave v2**, 2021–2024: 1.38M raw events, 89,652 unique borrowers, 4.31M valid borrower-day observations).

## Core Hypothesis & Protocol
Standard lending protocols monitor solvency via a static ratio (*Health Factor*, $HF_{i,t}$), while classical credit risk models rely on terminal Gaussian distance-to-default (Merton). **Mark 0** tests whether three biophysically inspired mechanisms improve out-of-sample 72h liquidation prediction:
1. **Allostatic Load ($A_{i,t}$, Eq. 2):** Exponentially decaying memory ($\tau = 14$ days) of emergency defensive interventions (collateral top-ups or debt repayments when $HF_{i,t-1} < 1.25$).
2. **Non-Ergodic First Passage (Eq. 3):** Path-dependent ruin probability over $H = 72\text{h}$ under heavy-tailed Student-$t$ returns ($\nu = 3.5$) calibrated on net balance-sheet volatility (collateral minus volatile debt).
3. **Endogenous Cascade Coupling (Eq. 4):** Square-root price-impact feedback loop (Bouchaud) triggered by forced liquidations.

**Strict Anti-Overfitting Discipline:** All structural parameters ($\tau, h_0, \nu, Y$) are frozen before evaluation. Models are calibrated on **2021–2022** and evaluated once on a strictly frozen **2023–2024** test window using **PR-AUC**, **Brier Score**, and a **7-day block bootstrap** ($B = 200$, validation threshold $p < 0.01$).

## Main Results (Frozen Test: 2023–2024)

| Model | PR-AUC (Test) | Brier Score (Test) | vs. Baseline 1 ($\Delta$ PR-AUC) | Block Bootstrap $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline 1: Static HF** | `0.00227` | `0.001127` | — | — |
| **Baseline 2: Gaussian Merton (Net Vol)** | `0.00176` | `0.001168` | `-0.00051` | — |
| Mark 0 (A): Student-$t$ First Passage | `0.00180` | `0.001169` | `-0.00047` | — |
| **Mark 0 (B1): Static HF + Allostatic Load** | **`0.00285`** | **`0.001127`** | **`+0.00058` (+25.6%)** | `0.110` |
| Mark 0 (B2): First Passage + Allostatic Load | `0.00188` | `0.001162` | `-0.00039` | — |
| Mark 0 (C): First Passage + Cascade | `0.00181` | `0.001171` | `-0.00046` | — |
| **Mark 0 (Full): Eq. 2 + Eq. 3 + Eq. 4** | `0.00185` | `0.001164` | `-0.00042` | `0.970` |

*Base rate (72h liquidation frequency on 2023–2024 test set): `0.00111` (2,228 events over 2,002,997 observations).*

### Verdict: Falsified under Pre-Registered Criteria
Under our pre-registered binary rule ($p < 0.01$ against both baselines with $\ge 2$ positive ablations), **Mark 0 (Full) is falsified**:
* **Volatility-normalized models underperform in calm/bull regimes:** Dividing $\ln(HF)$ by noisy local net volatility degrades ranking relative to static $HF$ (both Merton and Student-$t$ First Passage drop from `0.00227` to `~0.00180`).
* **Allostatic Load ($A_{i,t}$) is the sole consistent positive signal:** Adding $A_{i,t}$ to static $HF$ lifts out-of-sample PR-AUC by **+25.6%** (`0.00227` $\to$ `0.00285`) with no Brier degradation, though block-bootstrap significance ($p = 0.110$) remains above the strict $0.01$ threshold due to temporal clustering of liquidations.
* **Cascade coupling remains inactive** during the 2023–2024 bull regime lacking systemic drawdowns comparable to May 2021 or June 2022.

![Precision-Recall Curves](figures/fig1_pr_curves.png)
![Ablation and Bootstrap](figures/fig2_ablation_bootstrap.png)

## Reproducibility Pipeline
```bash
# 1. Create environment
conda create -n living_market python=3.11 -y
conda activate living_market
pip install -r requirements.txt

# 2. Fetch raw data (Binance 1h prices + HyperSync Aave v2 logs)
export HYPERSYNC_API_TOKEN="your_token_here"
python src/01_fetch_prices.py
python src/01b_fetch_aave.py

# 3. Decode events, replay balances (Numba), evaluate & generate figures
python src/02_decode_aave.py
python src/03_build_panel.py
python src/05_mark0_full_bootstrap.py
python src/06_generate_figures.py