import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.preprocessing import StandardScaler

# --- CHEMINS ---
PANEL_V2_PATH = Path("data/processed/panel_daily.parquet")
PANEL_V3_PATH = Path("data/processed/panel_v3_daily.parquet")
OUT_CSV = Path("results/mark02_v3_metrics.csv")

# --- PARAMÈTRES BOOTSTRAP ---
BLOCK_DAYS = 7
N_BOOT = 500
N_BINS = 2000
SEED = 42


def normalize_columns(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Aligne les noms de colonnes entre panel v2 et panel v3."""
    col_map = {}
    candidates = {
        "hf": ["hf", "health_factor", "HF"],
        "allostatic_load": ["allostatic_load", "A_allo", "A_it", "allo"],
        "sigma_net": ["sigma_net", "vol_net", "sigma_eff"],
        "liq_72h": ["liq_72h", "y_72h", "target_72h", "liquidated_72h"],
    }
    for target, aliases in candidates.items():
        if target in df.columns:
            continue
        for a in aliases:
            if a in df.columns:
                col_map[a] = target
                break

    if col_map:
        df = df.rename(columns=col_map)

    # Si sigma_net manque dans v2 mais que net_eth / net_wbtc et les vol existent
    if "sigma_net" not in df.columns and {"net_eth", "net_wbtc"}.issubset(df.columns):
        ve = df["vol_eth_72h"].to_numpy(dtype=np.float64) if "vol_eth_72h" in df.columns else 0.03
        vb = df["vol_btc_72h"].to_numpy(dtype=np.float64) if "vol_btc_72h" in df.columns else 0.025
        we = df["net_eth"].to_numpy(dtype=np.float64)
        wb = df["net_wbtc"].to_numpy(dtype=np.float64)
        df["sigma_net"] = np.sqrt(np.maximum((we * ve) ** 2 + (wb * vb) ** 2 + 2.0 * 0.85 * we * wb * ve * vb, 0.0))

    required = ["hf", "allostatic_load", "sigma_net", "liq_72h"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(
            f"Colonnes manquantes dans {name} : {missing}\n"
            f"Colonnes disponibles : {list(df.columns)}"
        )
    return df


def build_features(df: pd.DataFrame) -> dict[str, np.ndarray]:
    hf = np.clip(df["hf"].to_numpy(dtype=np.float64), 1.0, 5.0)
    ln_hf = np.log(hf)
    sigma = np.nan_to_num(df["sigma_net"].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    ln_allo = np.log1p(np.maximum(df["allostatic_load"].to_numpy(dtype=np.float64), 0.0))

    return {
        "M0_HF": ln_hf.reshape(-1, 1),
        "M1_HF_Vol": np.column_stack([ln_hf, sigma]),
        "M2_HF_Allo": np.column_stack([ln_hf, ln_allo]),
        "M3_Full_Decoupled": np.column_stack([ln_hf, sigma, ln_allo]),
    }


def pr_auc_from_hist(pos_counts: np.ndarray, tot_counts: np.ndarray) -> float:
    """PR-AUC exacte sur histogramme trié par score décroissant."""
    total_pos = pos_counts.sum()
    if total_pos <= 0:
        return 0.0
    # Parcours du bin le plus risqué (score max) vers le plus bas
    p_rev = pos_counts[::-1]
    t_rev = tot_counts[::-1]
    tp = np.cumsum(p_rev)
    fp_tp = np.cumsum(t_rev)
    mask = p_rev > 0
    precision = tp[mask] / fp_tp[mask]
    delta_recall = p_rev[mask] / total_pos
    return float(np.sum(precision * delta_recall))


def precompute_block_histograms(
    preds: dict[str, np.ndarray],
    y: np.ndarray,
    block_ids: np.ndarray,
    n_blocks: int,
    n_bins: int = N_BINS,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Pré-agrège chaque bloc de 7 jours en n_bins quantiles pour un bootstrap ultra-rapide."""
    pos_hists = {}
    tot_hists = {}

    for name, p in preds.items():
        # Bornes sur quantiles pour une résolution maximale dans la queue haute
        edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        edges = np.unique(edges)
        nb = len(edges) - 1
        bin_idx = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, nb - 1)

        flat_idx = block_ids * nb + bin_idx
        tot = np.bincount(flat_idx, minlength=n_blocks * nb).reshape(n_blocks, nb)
        pos = np.bincount(flat_idx, weights=y, minlength=n_blocks * nb).reshape(n_blocks, nb)

        pos_hists[name] = pos
        tot_hists[name] = tot

    return pos_hists, tot_hists


def main():
    t0 = time.perf_counter()
    print("=== MARK 0.2 — ÉVALUATION VIERGE SUR AAVE V3 (ENTRAÎNEMENT GELÉ V2) ===")

    # 1. Chargement Aave v2 (train) & Aave v3 (test vierge)
    print(f"Chargement Train (Aave v2) : {PANEL_V2_PATH}")
    df_v2 = normalize_columns(pd.read_parquet(PANEL_V2_PATH), "Aave v2")
    y_v2 = df_v2["liq_72h"].to_numpy(dtype=np.int8)
    X_v2_dict = build_features(df_v2)
    print(f"  -> Train v2 : {len(df_v2):,} obs | {int(y_v2.sum()):,} pos (taux = {y_v2.mean():.5f})")

    print(f"Chargement Test vierge (Aave v3) : {PANEL_V3_PATH}")
    df_v3 = normalize_columns(pd.read_parquet(PANEL_V3_PATH), "Aave v3")
    y_v3 = df_v3["liq_72h"].to_numpy(dtype=np.int8)
    days_v3 = df_v3["day"].to_numpy(dtype=np.int32)
    X_v3_dict = build_features(df_v3)
    print(f"  -> Test v3  : {len(df_v3):,} obs | {int(y_v3.sum()):,} pos (taux = {y_v3.mean():.5f})\n")

    # 2. Entraînement gelé sur v2 & prédiction unique sur v3
    preds_v3 = {}
    metrics = []

    for name in ["M0_HF", "M1_HF_Vol", "M2_HF_Allo", "M3_Full_Decoupled"]:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_v2_dict[name])
        X_te = scaler.transform(X_v3_dict[name])

        clf = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
        clf.fit(X_tr, y_v2)

        p_te = clf.predict_proba(X_te)[:, 1]
        preds_v3[name] = p_te

        pr_auc = average_precision_score(y_v3, p_te)
        brier = brier_score_loss(y_v3, p_te)
        coefs = np.round(clf.coef_[0], 4).tolist()

        metrics.append(
            {
                "model": name,
                "pr_auc": pr_auc,
                "brier": brier,
                "coefs_v2": str(coefs),
            }
        )
        print(f"  {name:18s} | PR-AUC = {pr_auc:.6f} | Brier = {brier:.6f} | Coefs(v2) = {coefs}")

    # 3. Bootstrap par blocs temporels de 7 jours sur Aave v3
    block_ids = (days_v3 - days_v3.min()) // BLOCK_DAYS
    n_blocks = int(block_ids.max()) + 1
    print(f"\nBootstrap par blocs de {BLOCK_DAYS} jours ({n_blocks} blocs, B = {N_BOOT})...")

    pos_hists, tot_hists = precompute_block_histograms(preds_v3, y_v3, block_ids, n_blocks)

    # Sanity check : écart max entre PR-AUC exacte et PR-AUC histogramme
    for row in metrics:
        m = row["model"]
        approx = pr_auc_from_hist(pos_hists[m].sum(axis=0), tot_hists[m].sum(axis=0))
        row["hist_err"] = abs(approx - row["pr_auc"])

    rng = np.random.default_rng(SEED)
    boot_pr = {m: np.empty(N_BOOT, dtype=np.float64) for m in preds_v3}

    for b in range(N_BOOT):
        sampled = rng.integers(0, n_blocks, size=n_blocks)
        weights = np.bincount(sampled, minlength=n_blocks).astype(np.float64)
        for m in preds_v3:
            p_sum = weights @ pos_hists[m]
            t_sum = weights @ tot_hists[m]
            boot_pr[m][b] = pr_auc_from_hist(p_sum, t_sum)

    # 4. Comparaisons & p-values unilatérales (H1 : delta > 0)
    comparisons = [
        ("M2_HF_Allo", "M0_HF", "Allostasie vs HF seul"),
        ("M3_Full_Decoupled", "M0_HF", "Complet découplé vs HF seul"),
        ("M3_Full_Decoupled", "M1_HF_Vol", "Complet découplé vs HF + Vol"),
        ("M1_HF_Vol", "M0_HF", "Volatilité seule vs HF seul"),
    ]

    print("\n--- RÉSULTATS DU BOOTSTRAP (BLOCS DE 7 JOURS) ---")
    pvals = {}
    for m_new, m_base, label in comparisons:
        pr_new = next(r["pr_auc"] for r in metrics if r["model"] == m_new)
        pr_base = next(r["pr_auc"] for r in metrics if r["model"] == m_base)
        delta_obs = pr_new - pr_base
        rel_pct = 100.0 * delta_obs / pr_base

        deltas_b = boot_pr[m_new] - boot_pr[m_base]
        ci_low, ci_high = np.quantile(deltas_b, [0.025, 0.975])
        p_val = float((np.sum(deltas_b <= 0.0) + 1) / (N_BOOT + 1))
        pvals[(m_new, m_base)] = p_val

        print(
            f"  {label:30s} : ΔPR-AUC = {delta_obs:+.6f} ({rel_pct:+6.2f}%) | "
            f"IC95% [{ci_low:+.6f}, {ci_high:+.6f}] | p = {p_val:.4f}"
        )

    # 5. Verdict binaire pré-enregistré
    p_m3_m0 = pvals[("M3_Full_Decoupled", "M0_HF")]
    p_m3_m1 = pvals[("M3_Full_Decoupled", "M1_HF_Vol")]
    verdict = "VALIDÉ" if (p_m3_m0 < 0.01 and p_m3_m1 < 0.01) else "FALSIFIÉ"

    print("\n" + "=" * 68)
    print(f"VERDICT BINAIRE MARK 0.2 (AAVE V3 VIERGE) : {verdict}")
    print(f"  Critère : M3 > M0 (p = {p_m3_m0:.4f}) ET M3 > M1 (p = {p_m3_m1:.4f}) au seuil p < 0.01")
    print("=" * 68)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(OUT_CSV, index=False)
    print(f"\nRésultats sauvegardés dans {OUT_CSV} ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()