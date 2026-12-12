import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- CONFIGURATION ---
SYMBOLS = ["ETHUSDT", "BTCUSDT"]
START_DATE = "2021-01-01 00:00:00"
END_DATE = "2024-12-31 23:00:00"
OUT_PATH = Path("data/raw/prices_1h.csv")


def fetch_binance_klines(symbol: str, start_str: str, end_str: str) -> pd.DataFrame:
    """Télécharge les bougies horaires (prix + volume) via l'endpoint public Binance."""
    url_base = "https://data-api.binance.vision/api/v3/klines"
    start_ms = int(pd.Timestamp(start_str, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(end_str, tz="UTC").timestamp() * 1000)

    rows = []
    current_ms = start_ms

    print(f"Téléchargement de {symbol} (1h) de {start_str[:10]} à {end_str[:10]}...")
    while current_ms <= end_ms:
        url = (
            f"{url_base}?symbol={symbol}&interval=1h"
            f"&startTime={current_ms}&endTime={end_ms}&limit=1000"
        )
        with urllib.request.urlopen(url, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        if not data:
            break

        rows.extend(data)
        last_open_time = data[-1][0]
        if last_open_time <= current_ms:
            break
        current_ms = last_open_time + 3_600_000  # +1 heure en millisecondes
        time.sleep(0.08)

    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ],
    )
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close"] = df["close"].astype(float)
    df["quote_volume"] = df["quote_volume"].astype(float)  # Volume en USDT (proxy V_t)
    df = df[["timestamp", "close", "quote_volume"]].drop_duplicates("timestamp")
    return df.set_index("timestamp").sort_index()


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    frames = {}
    for sym in SYMBOLS:
        coin = sym.replace("USDT", "")
        df = fetch_binance_klines(sym, START_DATE, END_DATE)
        frames[f"price_{coin}"] = df["close"]
        frames[f"vol_usd_{coin}"] = df["quote_volume"]

    panel = pd.DataFrame(frames).ffill()

    # Log-rendements horaires et volatilité locale annualisée (fenêtre 72h) pour Éq. 3 & 4
    panel["ret_ETH"] = np.log(panel["price_ETH"] / panel["price_ETH"].shift(1))
    panel["sigma_72h_ETH"] = panel["ret_ETH"].rolling(72).std() * np.sqrt(24 * 365)

    # Sauvegarde
    panel.to_csv(OUT_PATH)
    print(f"\nTerminé ! {len(panel):,} heures sauvegardées dans {OUT_PATH}")
    print(f"Valeurs manquantes : {panel[['price_ETH', 'price_BTC']].isna().sum().to_dict()}")
    print(f"Pire chute horaire ETH : {panel['ret_ETH'].min():.2%} le {panel['ret_ETH'].idxmin()}")

    # Visualisation interactive (vérification visuelle + séparation Train / Test)
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        subplot_titles=(
            "Prix horaire ETH (USDT) — Calibration (2021–2022) vs Test gelé (2023–2024)",
            "Volatilité locale réalisée (fenêtre glissante 72h, annualisée)",
        ),
    )
    fig.add_trace(
        go.Scatter(x=panel.index, y=panel["price_ETH"], name="ETH (USDT)", line=dict(color="#3b82f6")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=panel.index, y=panel["sigma_72h_ETH"], name="Volatilité 72h", line=dict(color="#f97316")),
        row=2, col=1,
    )

    # Ligne verticale de coupure Walk-Forward (1er janvier 2023)
    split_date = "2023-01-01"
    for r in (1, 2):
        fig.add_vline(x=split_date, line_dash="dash", line_color="red", row=r, col=1)

    fig.update_layout(height=700, template="plotly_dark", title_text="Mark 0 — Dataset Prix Horaires (ETH)")
    fig.show()


if __name__ == "__main__":
    main()