from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- CONFIGURATION ---
RAW_DIR = Path("data/raw/aave_v2_parquet")
PRICES_PATH = Path("data/raw/prices_1h.csv")
OUT_PATH = Path("data/processed/aave_events_clean.parquet")

TOPIC_MAP = {
    "0xde6857219544bb5b7746f48ed30be6386fefc61b2f864cacf559893bf50fd951": "Deposit",
    "0x3115d1449a7b732c986cba18244e897a450f61e1bb8d589cd2e69e6c8924f9f7": "Withdraw",
    "0xc6a898309e823ee50bac64e45ca8adba6690e99e7841c45d754e2a38e9019d9b": "Borrow",
    "0x4cdde6e09bb755c9a5589ebaec640bbfedff1362d4b255ebf8339782b9942faa": "Repay",
    "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286": "LiquidationCall",
}

# 5 actifs majeurs Aave v2 (adresse en minuscules -> (symbole, décimales))
ASSETS = {
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": ("WETH", 18),
    "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599": ("WBTC", 8),
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": ("USDC", 6),
    "0xdac17f958d2ee523a2206206994597c13d831ec7": ("USDT", 6),
    "0x6b175474e89094c44da98b954eedeac495271d0f": ("DAI", 18),
}


def to_int_series(s: pd.Series) -> pd.Series:
    """Convertit proprement une série d'entiers ou de chaînes hexadécimales en int64."""
    if pd.api.types.is_integer_dtype(s):
        return s.astype("int64")
    return s.apply(lambda x: int(x, 16) if isinstance(x, str) else int(x)).astype("int64")


def extract_address(topic: pd.Series) -> pd.Series:
    """Extrait l'adresse Ethereum (40 derniers caractères hex) d'un topic 32 octets."""
    return "0x" + topic.str[-40:].str.lower()


def decode_uint256(data_series: pd.Series, word_index: int) -> np.ndarray:
    """Décode le mot uint256 n° word_index (0 = octets 0..32, 1 = octets 32..64) depuis data hex."""
    start = 2 + word_index * 64
    end = start + 64
    slices = data_series.str.slice(start, end)
    return np.array([int(x, 16) if x and len(x) == 64 else 0 for x in slices], dtype=np.float64)


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("1/4 Chargement des fichiers Parquet...")
    logs = pd.read_parquet(RAW_DIR / "logs.parquet")
    blocks = pd.read_parquet(RAW_DIR / "blocks.parquet")

    # Normalisation des types de jointure
    logs["block_number"] = to_int_series(logs["block_number"])
    logs["log_index"] = to_int_series(logs["log_index"])
    blocks["number"] = to_int_series(blocks["number"])
    blocks["timestamp"] = to_int_series(blocks["timestamp"])

    logs = logs.merge(blocks[["number", "timestamp"]], left_on="block_number", right_on="number", how="left")
    logs["datetime"] = pd.to_datetime(logs["timestamp"], unit="s", utc=True)
    logs["event"] = logs["topic0"].str.lower().map(TOPIC_MAP)

    print("2/4 Décodage des adresses et des montants (ABI Aave v2)...")
    t1 = extract_address(logs["topic1"])
    t2 = extract_address(logs["topic2"])
    t3 = extract_address(logs["topic3"])

    is_liq = logs["event"] == "LiquidationCall"
    is_dep_bor = logs["event"].isin(["Deposit", "Borrow"])

    # Utilisateur (titulaire de la position) : topic3 pour LiquidationCall, topic2 sinon
    logs["user"] = np.where(is_liq, t3, t2)
    # Actif principal : collateralAsset (topic1) pour LiquidationCall, reserve (topic1) sinon
    logs["asset_addr"] = t1
    # Actif de dette (uniquement pour LiquidationCall)
    logs["debt_asset_addr"] = np.where(is_liq, t2, None)

    # Filtrage sur les 5 actifs majeurs
    logs["asset"] = logs["asset_addr"].map(lambda a: ASSETS[a][0] if a in ASSETS else None)
    logs["decimals"] = logs["asset_addr"].map(lambda a: ASSETS[a][1] if a in ASSETS else np.nan)
    logs = logs.dropna(subset=["asset"]).copy()

    # Décodage des montants selon la signature ABI de chaque événement
    # Deposit & Borrow : amount = mot 1 | Withdraw & Repay : amount = mot 0
    # LiquidationCall : debtToCover = mot 0, liquidatedCollateralAmount = mot 1
    w0 = decode_uint256(logs["data"], 0)
    w1 = decode_uint256(logs["data"], 1)

    is_liq = (logs["event"] == "LiquidationCall").values
    is_dep_bor = logs["event"].isin(["Deposit", "Borrow"]).values

    raw_amount = np.where(is_dep_bor | is_liq, w1, w0)
    logs["amount"] = raw_amount / (10.0 ** logs["decimals"].values)

    # Sauvegarde du fichier propre
    keep_cols = ["datetime", "block_number", "log_index", "event", "user", "asset", "amount"]
    clean = logs[keep_cols].sort_values(["block_number", "log_index"]).reset_index(drop=True)
    clean.to_parquet(OUT_PATH, index=False)

    print(f"\n3/4 Terminé ! {len(clean):,} événements décodés (5 actifs majeurs) sauvegardés dans {OUT_PATH}")
    print("\nRépartition par événement :")
    print(clean["event"].value_counts())
    print("\nRépartition par actif :")
    print(clean["asset"].value_counts())
    print(f"\nNombre d'utilisateurs uniques : {clean['user'].nunique():,}")

# 4/4 Visualisation : Prix ETH vs Liquidations horaires (haute lisibilité)
    print("\n4/4 Génération du graphique Prix ETH vs Liquidations Aave v2...")
    prices = pd.read_csv(PRICES_PATH, index_col=0, parse_dates=True)
    liq = clean[clean["event"] == "LiquidationCall"].copy()
    liq["hour"] = liq["datetime"].dt.floor("h")
    liq_hourly = liq.groupby("hour").size().reindex(prices.index, fill_value=0)

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=(
            "Prix horaire ETH (USDT)",
            "Liquidations horaires réelles sur Aave v2 (5 actifs majeurs)",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=prices.index, y=prices["price_ETH"],
            name="ETH (USDT)", line=dict(color="#38bdf8", width=1.5),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=liq_hourly.index, y=liq_hourly.values,
            name="Liquidations / heure",
            mode="lines",
            line=dict(color="#FF1E1E", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(255, 30, 30, 0.35)",
        ),
        row=2, col=1,
    )
    for r in (1, 2):
        fig.add_vline(x="2023-01-01", line_dash="dash", line_color="#facc15", line_width=2, row=r, col=1)

    fig.update_layout(
        height=750,
        template="plotly_dark",
        title_text="Mark 0 — Prix ETH vs Cascades de Liquidations Aave v2 (2021–2024)",
    )
    fig.show()


if __name__ == "__main__":
    main()