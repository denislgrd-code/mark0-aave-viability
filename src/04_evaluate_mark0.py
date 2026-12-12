from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

# --- CONFIGURATION ---
PANEL_PATH = Path("data/processed/panel_daily.parquet")
PRICES_PATH = Path("data/raw/prices_1h.csv")
SPLIT_DATE = "2023-01-01"
HORIZON_H = 72  # 72 heures (cible liq_72h)


@njit
def simulate_std_min_student_t(horizon_h, df_t=3.5, n_paths=200_000):
    """Simule une seule fois la distribution du creux minimal M_H d'une marche Student-t unitaire."""
    scale_corr = np.sqrt((df_t - 2.0) / df_t)
    mins = np.empty(n_paths, dtype=np.float64)
    for p in range(n_paths):
        cum = 0.0
        m = 0.0
        for _ in range(horizon_h):
            z = np.random.standard_normal()
            chi2 = np.random.gamma(df_t * 0.5, 2.0)
            cum += scale_corr * (z / np.sqrt(chi2 / df_t))
            if cum < m:
                m = cum
        mins[p] = m
    return np.sort(mins)


def mc_first_passage_student_t(hf_arr, sigma_h_arr, min_dist_sorted):
    """Éq. 3 exacte par recherche dichotomique sur la CDF empirique de M_H."""
    barrier = -np.log(np.maximum(hf_arr, 1.0)) / np.maximum(sigma_h_arr, 1e-8)
    idx = np.searchsorted(min_dist_sorted, barrier, side="right")
    return idx / len(min_dist_sorted)


def main():
    print("1/4 Chargement du panel et de la volatilité locale...")
    panel = pd.read_parquet(PANEL_PATH)
    prices = pd.read_csv(PRICES_PATH, index_col=0, parse_dates=True)

    # Volatilité horaire locale (fenêtre 72h) ramenée au pas journalier
    prices["sigma_1h"] = prices["ret_ETH"].rolling(72).std()
    vol_daily = prices[["sigma_1h"]].resample("1D").last().ffill().bfill()

    panel = panel.merge(vol_daily, left_on="date", right_index=True, how="left")

    # Filtre d'hygiène : uniquement les positions vivantes et cohérentes (1.00 <= HF <= 5.00)
    before = len(panel)
    panel = panel[(panel["HF"] >= 1.00) & (panel["HF"] <= 5.00)].copy()
    print(f"Filtre positions cohérentes (1.0 <= HF <= 5.0) : {len(panel):,} / {before:,} lignes conservées")

    # Séparation stricte Walk-Forward : Calibration (2021-2022) vs Test gelé (2023-2024)
    train = panel[panel["date"] < SPLIT_DATE].copy()
    test = panel[panel["date"] >= SPLIT_DATE].copy()
    print(f"Train (2021-2022) : {len(train):,} obs ({train['liq_72h'].sum():,} liq)")
    print(f"Test  (2023-2024) : {len(test):,} obs ({test['liq_72h'].sum():,} liq)")

    print("\n2/4 Calcul des scores Baselines & Mark 0...")
    for df in (train, test):
        # Baseline 1 : -HF (plus HF est bas, plus le risque est élevé)
        df["score_b1_hf"] = -df["HF"]

        # Baseline 2 : Probabilité gaussienne terminale à H=72h (type Merton / VaR)
        sig_H = df["sigma_1h"].values * np.sqrt(HORIZON_H)
        z_merton = -np.log(df["HF"].values) / np.maximum(sig_H, 1e-6)
        df["prob_b2_merton"] = norm.cdf(z_merton)

        # Transformation logarithmique robuste de la charge allostatique (anti-outliers)
        df["log_A"] = np.log1p(np.clip(df["A_allo"].values, 0.0, 5.0))

    # Éq. 3 : Monte-Carlo premier passage Student-t (200 000 trajectoires, ~2 secondes)
    print("   -> Simulation Monte-Carlo Numba (Premier passage Student-t, 200k paths)...")
    min_dist = simulate_std_min_student_t(HORIZON_H, df_t=3.5, n_paths=200_000)
    train["prob_fp_t"] = mc_first_passage_student_t(train["HF"].values, train["sigma_1h"].values, min_dist)
    test["prob_fp_t"] = mc_first_passage_student_t(test["HF"].values, test["sigma_1h"].values, min_dist)

    print("\n3/4 Calibration sur 2021-2022 et évaluation gelée sur 2023-2024 (Test d'ablation)...")
    y_train = train["liq_72h"].values
    y_test = test["liq_72h"].values

    models = {
        "Baseline 1 : HF statique seul": ["score_b1_hf"],
        "Baseline 2 : Merton Gaussien (terminal)": ["prob_b2_merton"],
        "Mark 0 (Ablation A) : Premier passage Student-t seul": ["prob_fp_t"],
        "Mark 0 (Ablation B) : HF + Charge allostatique A_it": ["score_b1_hf", "log_A"],
        "Mark 0 (Complet v1) : Premier passage + Charge allostatique": ["prob_fp_t", "log_A"],
    }

    print(f"\n{'Modèle':<60} | {'PR-AUC (Test)':>13} | {'Brier (Test)':>12}")
    print("-" * 92)

    for name, cols in models.items():
        clf = LogisticRegression(C=1.0)
        clf.fit(train[cols].values, y_train)
        preds = clf.predict_proba(test[cols].values)[:, 1]

        pr_auc = average_precision_score(y_test, preds)
        brier = brier_score_loss(y_test, preds)
        print(f"{name:<60} | {pr_auc:>13.5f} | {brier:>12.6f}")


if __name__ == "__main__":
    main()