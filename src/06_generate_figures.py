from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numba import njit
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve

# --- CONFIGURATION ---
PANEL_PATH = Path("data/processed/panel_daily.parquet")
PRICES_PATH = Path("data/raw/prices_1h.csv")
FIG_DIR = Path("figures")
RES_DIR = Path("results")

SPLIT_DATE = "2023-01-01"
HORIZON_H = 72
RHO_ETH_BTC = 0.85
PHI_LIQ = 0.50
Y_IMPACT = 0.50
N_BOOT = 200
SEED = 42


@njit
def simulate_std_min_student_t(horizon_h, df_t=3.5, n_paths=200_000, seed=42):
    np.random.seed(seed)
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
    barrier = -np.log(np.maximum(hf_arr, 1.0)) / np.maximum(sigma_h_arr, 1e-8)
    idx = np.searchsorted(min_dist_sorted, barrier, side="right")
    return idx / len(min_dist_sorted)


@njit
def compute_daily_cascade_impact(day_codes, n_days, hf_arr, c_usd_arr, w_long_arr, sig_1d_arr, vol_usd_arr, phi, y_imp):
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
        s, e = day_starts[d], day_ends[d]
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
                    if hf_arr[i] * (1.0 - w_long_arr[i] * x) <= 1.0:
                        q_liq += phi * c_usd_arr[i]
            delta_imp = y_imp * sig_d * np.sqrt(q_liq / v_day)
            x_new = min(0.85, delta_0 + delta_imp)
            if abs(x_new - x) < 1e-4:
                x = x_new
                break
            x = x_new
        cascade_drop_day[d] = delta_imp

    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = w_long_arr[i] * cascade_drop_day[day_codes[i]]
    return out


def block_bootstrap_diffs(y_true, preds_model, preds_base, block_ids, n_boot=200, seed=42):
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
        diffs[b] = average_precision_score(y_b, preds_model[idx]) - average_precision_score(y_b, preds_base[idx])
    return diffs, float(np.mean(diffs <= 0.0))


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    print("1/4 Reconstruction des scores gelés (2021-2022 -> 2023-2024)...")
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

    n_e, n_b = panel["net_eth"].values, panel["net_wbtc"].values
    s_e, s_b = panel["sig_1h_ETH"].values, panel["sig_1h_BTC"].values
    var_net = (n_e * s_e) ** 2 + (n_b * s_b) ** 2 + 2.0 * RHO_ETH_BTC * n_e * n_b * s_e * s_b
    panel["sig_1h_net"] = np.maximum(np.sqrt(np.maximum(var_net, 0.0)), 1e-4)
    panel["w_long_vol"] = np.clip(n_e + n_b, 0.0, 1.0)

    day_codes, unique_dates = pd.factorize(panel["date"])
    panel["cascade_stress"] = compute_daily_cascade_impact(
        day_codes.astype(np.int64), len(unique_dates),
        panel["HF"].values, panel["C_usd"].values, panel["w_long_vol"].values,
        panel["sig_1h_ETH"].values * np.sqrt(24.0), panel["vol_usd_day"].values,
        PHI_LIQ, Y_IMPACT,
    )
    panel["hf_eff_cascade"] = np.maximum(panel["HF"].values * (1.0 - panel["cascade_stress"].values), 1.0)

    panel["score_b1_hf"] = -panel["HF"]
    panel["prob_b2_merton"] = norm.cdf(-np.log(panel["HF"].values) / np.maximum(panel["sig_1h_net"].values * np.sqrt(HORIZON_H), 1e-6))
    panel["log_A"] = np.log1p(np.clip(panel["A_allo"].values, 0.0, 5.0))

    min_dist = simulate_std_min_student_t(HORIZON_H, df_t=3.5, n_paths=200_000, seed=SEED)
    panel["prob_fp_t"] = mc_first_passage_student_t(panel["HF"].values, panel["sig_1h_net"].values, min_dist)
    panel["prob_fp_cascade"] = mc_first_passage_student_t(panel["hf_eff_cascade"].values, panel["sig_1h_net"].values, min_dist)

    train = panel[panel["date"] < SPLIT_DATE]
    test = panel[panel["date"] >= SPLIT_DATE]
    y_train, y_test = train["liq_72h"].values, test["liq_72h"].values
    base_rate = y_test.mean()

    models = {
        "Baseline 1: Static HF": ["score_b1_hf"],
        "Baseline 2: Gaussian Merton (Net Vol)": ["prob_b2_merton"],
        "Mark 0 (A): Student-t First Passage": ["prob_fp_t"],
        "Mark 0 (B1): Static HF + Allostatic Load": ["score_b1_hf", "log_A"],
        "Mark 0 (B2): First Passage + Allostatic Load": ["prob_fp_t", "log_A"],
        "Mark 0 (C): First Passage + Cascade": ["prob_fp_cascade", "cascade_stress"],
        "Mark 0 (Full): Eq. 2 + Eq. 3 + Eq. 4": ["prob_fp_cascade", "log_A", "cascade_stress"],
    }

    preds_store = {}
    rows = []
    for name, cols in models.items():
        clf = LogisticRegression(C=1.0)
        clf.fit(train[cols].values, y_train)
        preds = clf.predict_proba(test[cols].values)[:, 1]
        preds_store[name] = preds
        rows.append({
            "Model": name,
            "PR_AUC_Test": average_precision_score(y_test, preds),
            "Brier_Test": brier_score_loss(y_test, preds),
        })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(RES_DIR / "metrics_summary.csv", index=False)

    # --- FIGURE 1 : Courbes Precision-Recall ---
    print("2/4 Génération de Figure 1 (Precision-Recall Curves)...")
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    plot_cfg = [
        ("Mark 0 (B1): Static HF + Allostatic Load", "#059669", "-", 2.2),
        ("Baseline 1: Static HF", "#1d4ed8", "-", 2.0),
        ("Mark 0 (Full): Eq. 2 + Eq. 3 + Eq. 4", "#dc2626", "--", 1.8),
        ("Baseline 2: Gaussian Merton (Net Vol)", "#6b7280", ":", 1.8),
    ]
    for name, color, ls, lw in plot_cfg:
        prec, rec, _ = precision_recall_curve(y_test, preds_store[name])
        ap = summary_df.loc[summary_df["Model"] == name, "PR_AUC_Test"].values[0]
        # Sous-échantillonnage régulier pour un PDF léger et net
        step = max(1, len(rec) // 2000)
        ax.plot(rec[::step], prec[::step], label=f"{name} (AP = {ap:.5f})", color=color, linestyle=ls, linewidth=lw)

    ax.axhline(base_rate, color="#111827", linestyle="-.", linewidth=1.1, alpha=0.7, label=f"Random Baseline (Base rate = {base_rate:.5f})")
    ax.set_yscale("log")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(base_rate * 0.6, 0.05)
    ax.set_xlabel("Recall (Fraction of 72h Liquidations Detected)")
    ax.set_ylabel("Precision (Log Scale)")
    ax.set_title("Out-of-Sample Precision-Recall Curves — Aave v2 (Frozen Test: 2023–2024)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_pr_curves.png", dpi=300)
    fig.savefig(FIG_DIR / "fig1_pr_curves.pdf")
    plt.close(fig)

    # --- FIGURE 2 : Ablation + Bootstrap par blocs ---
    print("3/4 Calcul du bootstrap par blocs et génération de Figure 2...")
    test_days = (test["date"] - test["date"].min()).dt.days.values
    block_ids = test_days // 7

    diffs_ha, pv_ha = block_bootstrap_diffs(
        y_test, preds_store["Mark 0 (B1): Static HF + Allostatic Load"],
        preds_store["Baseline 1: Static HF"], block_ids, n_boot=N_BOOT, seed=SEED
    )
    diffs_full, pv_full = block_bootstrap_diffs(
        y_test, preds_store["Mark 0 (Full): Eq. 2 + Eq. 3 + Eq. 4"],
        preds_store["Baseline 1: Static HF"], block_ids, n_boot=N_BOOT, seed=SEED
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panneau gauche : Barres d'ablation
    df_plot = summary_df.iloc[::-1].reset_index(drop=True)
    colors = []
    for m in df_plot["Model"]:
        if "B1" in m:
            colors.append("#059669")
        elif "Baseline 1" in m:
            colors.append("#1d4ed8")
        elif "Full" in m:
            colors.append("#dc2626")
        else:
            colors.append("#9ca3af")

    bars = ax1.barh(df_plot["Model"], df_plot["PR_AUC_Test"], color=colors, edgecolor="none", height=0.62)
    ax1.axvline(base_rate, color="#111827", linestyle="-.", linewidth=1.0, alpha=0.7, label=f"Base rate ({base_rate:.5f})")
    for bar, val in zip(bars, df_plot["PR_AUC_Test"]):
        ax1.text(val + 0.00004, bar.get_y() + bar.get_height() / 2, f"{val:.5f}", va="center", fontsize=8.5)
    ax1.set_xlim(0, df_plot["PR_AUC_Test"].max() * 1.18)
    ax1.set_xlabel("Out-of-Sample PR-AUC (2023–2024)")
    ax1.set_title("A. Ablation Study (Frozen Walk-Forward)")
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panneau droit : Distributions Bootstrap
    ax2.hist(diffs_ha * 1e3, bins=22, alpha=0.65, color="#059669", label=f"HF + Allostatic Load vs B1\n(p = {pv_ha:.3f})")
    ax2.hist(diffs_full * 1e3, bins=22, alpha=0.65, color="#dc2626", label=f"Mark 0 Full vs B1\n(p = {pv_full:.3f})")
    ax2.axvline(0.0, color="#111827", linestyle="--", linewidth=1.5)
    ax2.set_xlabel(r"$\Delta$ PR-AUC vs Baseline 1 ($\times 10^{-3}$)")
    ax2.set_ylabel("Bootstrap Replicates (B = 200)")
    ax2.set_title("B. 7-Day Block Bootstrap Significance Test")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ablation_bootstrap.png", dpi=300)
    fig.savefig(FIG_DIR / "fig2_ablation_bootstrap.pdf")
    plt.close(fig)

    print(f"4/4 Terminé ! Figures sauvegardées dans {FIG_DIR}/ et métriques dans {RES_DIR}/metrics_summary.csv")


if __name__ == "__main__":
    main()