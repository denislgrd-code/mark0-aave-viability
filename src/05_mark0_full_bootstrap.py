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
HORIZON_H = 72       # 72 heures (cible liq_72h)
RHO_ETH_BTC = 0.85   # Corrélation empirique ETH-BTC
PHI_LIQ = 0.50       # Close factor Aave v2
Y_IMPACT = 0.50      # Constante d'impact racine carrée (Bouchaud)
N_BOOT = 200         # Tirages bootstrap par blocs de 7 jours


@njit
def simulate_std_min_student_t(horizon_h, df_t=3.5, n_paths=200_000):
    """Éq. 3 : Distribution du creux minimal M_H d'une marche Student-t standardisée."""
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
    """Probabilité de premier passage exacte par recherche dichotomique sur M_H."""
    barrier = -np.log(np.maximum(hf_arr, 1.0)) / np.maximum(sigma_h_arr, 1e-8)
    idx = np.searchsorted(min_dist_sorted, barrier, side="right")
    return idx / len(min_dist_sorted)


@njit
def compute_daily_cascade_impact(day_codes, n_days, hf_arr, c_usd_arr, w_long_arr, sig_1d_arr, vol_usd_arr, phi, y_imp):
    """
    Éq. 4 : Boucle de rétroaction de cascade (Bouchaud) sur choc baissier ETH/WBTC.
    Seules les positions nettes LONG (w_long_arr > 0) perdent du HF lors d'un krach.
    """
    n = len(day_codes)
    day_starts = np.full(n_days, -1, dtype=np.int64)
    day_ends = np.full(n_days, -1, dtype=np.int64)
    for i in range(n):
        d = day_codes[i]
        if day_starts[d] == -1:
            day_starts[d] = i
        day_ends[d] = i + 1

    cascade_drop_day = np.zeros(n_days, dtype=np.float64)

    for d in range(n_days):
        s = day_starts[d]
        e = day_ends[d]
        if s == -1:
            continue

        sig_d = sig_1d_arr[s]
        v_day = max(vol_usd_arr[s], 1e7)
        delta_0 = min(max(2.0 * sig_d, 0.05), 0.25)
        x = delta_0
        delta_imp = 0.0

        for _ in range(6):
            q_liq = 0.0
            for i in range(s, e):
                if w_long_arr[i] > 0.0:
                    hf_stressed = hf_arr[i] * (1.0 - w_long_arr[i] * x)
                    if hf_stressed <= 1.0:
                        q_liq += phi * c_usd_arr[i]

            delta_imp = y_imp * sig_d * np.sqrt(q_liq / v_day)
            x_new = min(0.85, delta_0 + delta_imp)
            if abs(x_new - x) < 1e-4:
                x = x_new
                break
            x = x_new

        cascade_drop_day[d] = delta_imp

    out_cascade_stress = np.empty(n, dtype=np.float64)
    for i in range(n):
        d = day_codes[i]
        out_cascade_stress[i] = w_long_arr[i] * cascade_drop_day[d]

    return out_cascade_stress


def block_bootstrap_pvalue(y_true, preds_model, preds_base, block_ids, n_boot=200, seed=42):
    """Test unilatéral (p-value) par bootstrap par blocs temporels (blocs de 7 jours)."""
    rng = np.random.default_rng(seed)
    unique_blocks = np.unique(block_ids)
    n_blocks = len(unique_blocks)
    block_indices = [np.where(block_ids == b)[0] for b in unique_blocks]

    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_indices[c] for c in chosen])
        y_b = y_true[idx]
        if y_b.sum() == 0:
            diffs[b] = 0.0
            continue
        ap_m = average_precision_score(y_b, preds_model[idx])
        ap_0 = average_precision_score(y_b, preds_base[idx])
        diffs[b] = ap_m - ap_0

    p_val = np.mean(diffs <= 0.0)
    return float(np.mean(diffs)), float(p_val)


def main():
    print("1/5 Chargement du panel et calcul de la volatilité nette (collatéral - dette)...")
    panel = pd.read_parquet(PANEL_PATH)
    prices = pd.read_csv(PRICES_PATH, index_col=0, parse_dates=True)

    prices["ret_BTC"] = np.log(prices["price_BTC"] / prices["price_BTC"].shift(1))
    prices["sig_1h_ETH"] = prices["ret_ETH"].rolling(72).std()
    prices["sig_1h_BTC"] = prices["ret_BTC"].rolling(72).std()

    daily_mkt = pd.DataFrame({
        "sig_1h_ETH": prices["sig_1h_ETH"].resample("1D").last(),
        "sig_1h_BTC": prices["sig_1h_BTC"].resample("1D").last(),
        "vol_usd_day": (prices["vol_usd_ETH"] + prices["vol_usd_BTC"]).resample("1D").sum(),
    }).ffill().bfill()

    panel = panel.merge(daily_mkt, left_on="date", right_index=True, how="left")
    panel = panel[(panel["HF"] >= 1.00) & (panel["HF"] <= 5.00)].sort_values("date").reset_index(drop=True)

    # Volatilité horaire nette du Health Factor (couvre long, short et positions couvertes)
    n_e = panel["net_eth"].values
    n_b = panel["net_wbtc"].values
    s_e = panel["sig_1h_ETH"].values
    s_b = panel["sig_1h_BTC"].values
    var_net = (n_e * s_e) ** 2 + (n_b * s_b) ** 2 + 2.0 * RHO_ETH_BTC * n_e * n_b * s_e * s_b
    panel["sig_1h_net"] = np.maximum(np.sqrt(np.maximum(var_net, 0.0)), 1e-4)
    panel["w_long_vol"] = np.clip(n_e + n_b, 0.0, 1.0)

    print("2/5 Calcul de l'Éq. 4 (Couplage de cascade endogène, Numba)...")
    day_codes, unique_dates = pd.factorize(panel["date"])
    sig_1d_eth = panel["sig_1h_ETH"].values * np.sqrt(24.0)
    panel["cascade_stress"] = compute_daily_cascade_impact(
        day_codes.astype(np.int64),
        len(unique_dates),
        panel["HF"].values,
        panel["C_usd"].values,
        panel["w_long_vol"].values,
        sig_1d_eth,
        panel["vol_usd_day"].values,
        PHI_LIQ,
        Y_IMPACT,
    )
    panel["hf_eff_cascade"] = np.maximum(panel["HF"].values * (1.0 - panel["cascade_stress"].values), 1.0)

    print("3/5 Calcul des Baselines et de l'Éq. 3 (Premier passage Student-t sur volatilité nette)...")
    panel["score_b1_hf"] = -panel["HF"]
    sig_H_net = panel["sig_1h_net"].values * np.sqrt(HORIZON_H)
    panel["prob_b2_merton"] = norm.cdf(-np.log(panel["HF"].values) / np.maximum(sig_H_net, 1e-6))
    panel["log_A"] = np.log1p(np.clip(panel["A_allo"].values, 0.0, 5.0))

    min_dist = simulate_std_min_student_t(HORIZON_H, df_t=3.5, n_paths=200_000)
    panel["prob_fp_t"] = mc_first_passage_student_t(panel["HF"].values, panel["sig_1h_net"].values, min_dist)
    panel["prob_fp_cascade"] = mc_first_passage_student_t(panel["hf_eff_cascade"].values, panel["sig_1h_net"].values, min_dist)

    train = panel[panel["date"] < SPLIT_DATE]
    test = panel[panel["date"] >= SPLIT_DATE]
    y_train = train["liq_72h"].values
    y_test = test["liq_72h"].values

    print("\n4/5 Calibration (2021-2022) & Évaluation gelée (2023-2024) — Test d'ablation complet :")
    models = {
        "Baseline 1 : HF statique seul": ["score_b1_hf"],
        "Baseline 2 : Merton Gaussien (vol nette)": ["prob_b2_merton"],
        "Mark 0 (A) : Premier passage Student-t (vol nette)": ["prob_fp_t"],
        "Mark 0 (B1): HF + Charge allostatique A_it": ["score_b1_hf", "log_A"],
        "Mark 0 (B2): Premier passage + Charge allostatique A_it": ["prob_fp_t", "log_A"],
        "Mark 0 (C) : Premier passage + Cascade (Éq. 4)": ["prob_fp_cascade", "cascade_stress"],
        "Mark 0 (Complet) : Éq. 2 + Éq. 3 + Éq. 4": ["prob_fp_cascade", "log_A", "cascade_stress"],
    }

    preds_store = {}
    print(f"\n{'Modèle':<58} | {'PR-AUC (Test)':>13} | {'Brier (Test)':>12}")
    print("-" * 90)

    for name, cols in models.items():
        clf = LogisticRegression(C=1.0)
        clf.fit(train[cols].values, y_train)
        preds = clf.predict_proba(test[cols].values)[:, 1]
        preds_store[name] = preds

        pr_auc = average_precision_score(y_test, preds)
        brier = brier_score_loss(y_test, preds)
        print(f"{name:<58} | {pr_auc:>13.5f} | {brier:>12.6f}")

    print(f"\n5/5 Bootstrap par blocs temporels (blocs de 7 jours, B={N_BOOT}) sur Test 2023-2024...")
    test_days = (test["date"] - test["date"].min()).dt.days.values
    block_ids = test_days // 7

    p_b1 = preds_store["Baseline 1 : HF statique seul"]
    p_b2 = preds_store["Baseline 2 : Merton Gaussien (vol nette)"]
    p_hf_a = preds_store["Mark 0 (B1): HF + Charge allostatique A_it"]
    p_full = preds_store["Mark 0 (Complet) : Éq. 2 + Éq. 3 + Éq. 4"]

    d_ha_b1, pv_ha_b1 = block_bootstrap_pvalue(y_test, p_hf_a, p_b1, block_ids, n_boot=N_BOOT)
    d_fu_b1, pv_fu_b1 = block_bootstrap_pvalue(y_test, p_full, p_b1, block_ids, n_boot=N_BOOT)
    d_fu_b2, pv_fu_b2 = block_bootstrap_pvalue(y_test, p_full, p_b2, block_ids, n_boot=N_BOOT)

    print(f"Mark 0 (HF + A_it) vs Baseline 1 (HF statique) : ΔPR-AUC = {d_ha_b1:+.5f} | p-value = {pv_ha_b1:.4f}")
    print(f"Mark 0 (Complet)   vs Baseline 1 (HF statique) : ΔPR-AUC = {d_fu_b1:+.5f} | p-value = {pv_fu_b1:.4f}")
    print(f"Mark 0 (Complet)   vs Baseline 2 (Merton)      : ΔPR-AUC = {d_fu_b2:+.5f} | p-value = {pv_fu_b2:.4f}")


if __name__ == "__main__":
    main()