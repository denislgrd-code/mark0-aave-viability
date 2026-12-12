import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from numba import njit

# --- CHEMINS ---
RAW_V3_DIR = Path("data/raw/aave_v3_parquet")
OUT_PRICES = Path("data/processed/prices_v3_hourly.parquet")
OUT_EVENTS = Path("data/processed/aave_v3_events_clean.parquet")
OUT_PANEL = Path("data/processed/panel_v3_daily.parquet")

# --- PARAMÈTRES FIGÉS MARK 0 (ANTI-P-HACKING) ---
TAU_DAYS = 14.0
H0_TENSION = 1.25
RHO_ETH_BTC = 0.85
MIN_DEBT_USD = 100.0
HF_MIN, HF_MAX = 1.00, 5.00

# --- SIGNATURES TOPIC0 AAVE V3 POOL ---
TOPIC_SUPPLY = "0x2b627736bca15cd5381dcf80b0bf11fd197d01a037c52b927a881a10fb73ba61"
TOPIC_WITHDRAW = "0x3115d1449a7b732c986cba18244e897a450f61e1bb8d589cd2e69e6c8924f9f7"
TOPIC_BORROW = "0xb3d084820fb1a9decffb176436bd02558d15fac9b0ddfed8c465bc7359d7dce0"
TOPIC_REPAY = "0xa534c8dbe71f871f9f3530e97a74601fea17b426cae02e1c5aee42c96c784051"
TOPIC_LIQ = "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"

# --- LES 5 RÉSERVES MAJEURES (ETHEREUM MAINNET) ---
# Indices : 0=WETH, 1=WBTC, 2=USDC, 3=USDT, 4=DAI
RESERVE_INFO = {
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": (0, 18, 0.825),  # WETH
    "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599": (1, 8,  0.780),  # WBTC
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": (2, 6,  0.780),  # USDC
    "0xdac17f958d2ee523a2206206994597c13d831ec7": (3, 6,  0.780),  # USDT
    "0x6b175474e89094c44da98b954eedeac495271d0f": (4, 18, 0.770),  # DAI
}
LT_VEC = np.array([0.825, 0.780, 0.780, 0.780, 0.770], dtype=np.float64)


# =====================================================================
# 1. PRIX HORAIRES BINANCE (2023 -> AUJOURD'HUI)
# =====================================================================
def fetch_binance_hourly(symbol: str, start_ts_ms: int, end_ts_ms: int) -> pd.DataFrame:
    url = "https://api.binance.com/api/v3/klines"
    rows = []
    cur = start_ts_ms
    while cur < end_ts_ms:
        params = {
            "symbol": symbol,
            "interval": "1h",
            "startTime": cur,
            "endTime": end_ts_ms,
            "limit": 1000,
        }
        r = requests.get(url, params=params, timeout=20)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        last_open = batch[-1][0]
        if last_open <= cur:
            break
        cur = last_open + 3_600_000
        if len(batch) < 1000:
            break

    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbbav", "tbqav", "ignore",
        ],
    )
    df["ts"] = (df["open_time"] // 1000).astype(np.int64)
    df["close"] = df["close"].astype(np.float64)
    return df[["ts", "close"]].drop_duplicates("ts").sort_values("ts")


def load_or_fetch_prices() -> pd.DataFrame:
    if OUT_PRICES.exists():
        print(f"Prix horaires v3 déjà présents : {OUT_PRICES}")
        return pd.read_parquet(OUT_PRICES)

    print("Téléchargement des prix horaires Binance (ETHUSDT & BTCUSDT, 2023 -> aujourd'hui)...")
    start_ms = int(datetime(2023, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(time.time() * 1000)

    eth = fetch_binance_hourly("ETHUSDT", start_ms, end_ms).rename(columns={"close": "eth_price"})
    btc = fetch_binance_hourly("BTCUSDT", start_ms, end_ms).rename(columns={"close": "btc_price"})

    prices = pd.merge(eth, btc, on="ts", how="inner").sort_values("ts").reset_index(drop=True)
    prices["ret_eth"] = np.log(prices["eth_price"] / prices["eth_price"].shift(1))
    prices["ret_btc"] = np.log(prices["btc_price"] / prices["btc_price"].shift(1))
    prices["vol_eth_72h"] = prices["ret_eth"].rolling(72, min_periods=24).std().bfill()
    prices["vol_btc_72h"] = prices["ret_btc"].rolling(72, min_periods=24).std().bfill()

    OUT_PRICES.parent.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(OUT_PRICES, index=False)
    print(f"  -> {len(prices):,} heures sauvegardées dans {OUT_PRICES}")
    return prices


# =====================================================================
# 2. DÉCODAGE ABI DES LOGS AAVE V3
# =====================================================================
def parse_hex_or_int(val) -> int:
    if isinstance(val, str):
        val = val.strip()
        return int(val, 16) if val.startswith("0x") else int(val)
    return int(val)


def topic_to_addr(t) -> str:
    if not isinstance(t, str) or len(t) < 42:
        return ""
    return "0x" + t[-40:].lower()


def read_uint256(data_hex, word_idx: int) -> int:
    if not isinstance(data_hex, str) or not data_hex:
        return 0
    s = data_hex[2:] if data_hex.startswith("0x") else data_hex
    start = word_idx * 64
    chunk = s[start : start + 64]
    return int(chunk, 16) if len(chunk) == 64 else 0


def decode_v3_logs() -> pd.DataFrame:
    if OUT_EVENTS.exists():
        print(f"Événements décodés v3 déjà présents : {OUT_EVENTS}")
        return pd.read_parquet(OUT_EVENTS)

    log_files = sorted(RAW_V3_DIR.rglob("logs.parquet"))
    block_files = sorted(RAW_V3_DIR.rglob("blocks.parquet"))
    if not log_files:
        raise FileNotFoundError(f"Aucun logs.parquet trouvé dans {RAW_V3_DIR}")

    print(f"Lecture de {len(block_files)} fichiers blocks et {len(log_files)} fichiers logs...")
    blocks = pd.concat([pd.read_parquet(f) for f in block_files], ignore_index=True)
    blocks = blocks.drop_duplicates("number")
    blocks["num_int"] = blocks["number"].map(parse_hex_or_int).astype(np.int64)
    blocks["ts"] = blocks["timestamp"].map(parse_hex_or_int).astype(np.int64)
    block_ts = dict(zip(blocks["num_int"], blocks["ts"]))

    records = []
    for f in log_files:
        df = pd.read_parquet(f)
        if df.empty:
            continue

        bnums = df["block_number"].map(parse_hex_or_int).to_numpy(dtype=np.int64)
        lidx = df["log_index"].map(parse_hex_or_int).to_numpy(dtype=np.int64)
        t0s = df["topic0"].fillna("").astype(str).str.lower().to_numpy()
        t1s = df["topic1"].to_numpy(dtype=object)
        t2s = df["topic2"].to_numpy(dtype=object)
        t3s = df["topic3"].to_numpy(dtype=object)
        datas = df["data"].fillna("").astype(str).to_numpy()

        for i in range(len(df)):
            t0 = t0s[i]
            ts = block_ts.get(int(bnums[i]), 0)
            if ts == 0:
                continue

            if t0 == TOPIC_SUPPLY:
                res = topic_to_addr(t1s[i])
                if res not in RESERVE_INFO:
                    continue
                aid, dec, _ = RESERVE_INFO[res]
                user = topic_to_addr(t2s[i])  # onBehalfOf
                amt = read_uint256(datas[i], 1) / (10 ** dec)
                records.append((ts, int(bnums[i]), int(lidx[i]), user, 0, aid, amt, -1, 0.0))

            elif t0 == TOPIC_WITHDRAW:
                res = topic_to_addr(t1s[i])
                if res not in RESERVE_INFO:
                    continue
                aid, dec, _ = RESERVE_INFO[res]
                user = topic_to_addr(t2s[i])
                amt = read_uint256(datas[i], 0) / (10 ** dec)
                records.append((ts, int(bnums[i]), int(lidx[i]), user, 1, aid, amt, -1, 0.0))

            elif t0 == TOPIC_BORROW:
                res = topic_to_addr(t1s[i])
                if res not in RESERVE_INFO:
                    continue
                aid, dec, _ = RESERVE_INFO[res]
                user = topic_to_addr(t2s[i])  # onBehalfOf
                amt = read_uint256(datas[i], 1) / (10 ** dec)
                records.append((ts, int(bnums[i]), int(lidx[i]), user, 2, aid, amt, -1, 0.0))

            elif t0 == TOPIC_REPAY:
                res = topic_to_addr(t1s[i])
                if res not in RESERVE_INFO:
                    continue
                aid, dec, _ = RESERVE_INFO[res]
                user = topic_to_addr(t2s[i])
                amt = read_uint256(datas[i], 0) / (10 ** dec)
                records.append((ts, int(bnums[i]), int(lidx[i]), user, 3, aid, amt, -1, 0.0))

            elif t0 == TOPIC_LIQ:
                col_res = topic_to_addr(t1s[i])
                debt_res = topic_to_addr(t2s[i])
                user = topic_to_addr(t3s[i])
                col_aid, col_dec, _ = RESERVE_INFO.get(col_res, (-1, 18, 0.0))
                debt_aid, debt_dec, _ = RESERVE_INFO.get(debt_res, (-1, 18, 0.0))
                debt_cov = read_uint256(datas[i], 0) / (10 ** debt_dec) if debt_aid >= 0 else 0.0
                col_liq = read_uint256(datas[i], 1) / (10 ** col_dec) if col_aid >= 0 else 0.0
                records.append((ts, int(bnums[i]), int(lidx[i]), user, 4, col_aid, col_liq, debt_aid, debt_cov))

    events = pd.DataFrame(
        records,
        columns=["ts", "block", "log_idx", "user", "ev_type", "asset_id", "amount", "debt_asset_id", "debt_amount"],
    )
    events = events.sort_values(["user", "ts", "block", "log_idx"]).reset_index(drop=True)
    OUT_EVENTS.parent.mkdir(parents=True, exist_ok=True)
    events.to_parquet(OUT_EVENTS, index=False)
    n_users = events["user"].nunique()
    n_liqs = int((events["ev_type"] == 4).sum())
    print(f"  -> {len(events):,} événements décodés | {n_users:,} utilisateurs | {n_liqs:,} liquidations")
    return events


# =====================================================================
# 3. REPLAY CHRONOLOGIQUE NUMBA -> PANEL JOURNALIER V3
# =====================================================================
@njit
def replay_users_daily(
    user_starts,
    user_ends,
    ev_day,
    ev_type,
    ev_asset,
    ev_amt,
    ev_debt_asset,
    ev_debt_amt,
    day_eth_p,
    day_btc_p,
    day_eth_vol,
    day_btc_vol,
    lt_vec,
    n_days,
):
    n_users = len(user_starts)
    decay = np.exp(-1.0 / TAU_DAYS)

    max_rows = 15_000_000
    out_uid = np.empty(max_rows, dtype=np.int32)
    out_day = np.empty(max_rows, dtype=np.int32)
    out_hf = np.empty(max_rows, dtype=np.float32)
    out_col = np.empty(max_rows, dtype=np.float32)
    out_debt = np.empty(max_rows, dtype=np.float32)
    out_allo = np.empty(max_rows, dtype=np.float32)
    out_sigma = np.empty(max_rows, dtype=np.float32)
    out_liq72 = np.empty(max_rows, dtype=np.int8)

    row = 0

    for u in range(n_users):
        s = user_starts[u]
        e = user_ends[u]
        first_d = ev_day[s]
        last_d = n_days - 1

        liq_days = np.zeros(n_days, dtype=np.int8)
        has_borrow = False
        for k in range(s, e):
            if ev_type[k] == 2:
                has_borrow = True
            elif ev_type[k] == 4:
                liq_days[ev_day[k]] = 1
        if not has_borrow:
            continue

        col_q = np.zeros(5, dtype=np.float64)
        debt_q = np.zeros(5, dtype=np.float64)
        allo = 0.0
        hf_prev = 10.0

        ptr = s
        for d in range(first_d, last_d + 1):
            p0 = day_eth_p[d]
            p1 = day_btc_p[d]
            prices = np.array([p0, p1, 1.0, 1.0, 1.0], dtype=np.float64)

            allo *= decay
            defensive_usd = 0.0

            while ptr < e and ev_day[ptr] == d:
                et = ev_type[ptr]
                a = ev_asset[ptr]
                amt = ev_amt[ptr]
                if et == 0 and a >= 0:  # Supply
                    col_q[a] += amt
                    if hf_prev < H0_TENSION:
                        defensive_usd += amt * prices[a]
                elif et == 1 and a >= 0:  # Withdraw
                    col_q[a] = max(0.0, col_q[a] - amt)
                elif et == 2 and a >= 0:  # Borrow
                    debt_q[a] += amt
                elif et == 3 and a >= 0:  # Repay
                    debt_q[a] = max(0.0, debt_q[a] - amt)
                    if hf_prev < H0_TENSION:
                        defensive_usd += amt * prices[a]
                elif et == 4:  # LiquidationCall
                    if a >= 0:
                        col_q[a] = max(0.0, col_q[a] - amt)
                    da = ev_debt_asset[ptr]
                    if da >= 0:
                        debt_q[da] = max(0.0, debt_q[da] - ev_debt_amt[ptr])
                ptr += 1

            col_usd = 0.0
            col_lt = 0.0
            debt_usd = 0.0
            for a in range(5):
                c_val = col_q[a] * prices[a]
                d_val = debt_q[a] * prices[a]
                col_usd += c_val
                col_lt += c_val * lt_vec[a]
                debt_usd += d_val

            if col_usd > 1.0 and defensive_usd > 0.0:
                allo += defensive_usd / col_usd

            if debt_usd >= MIN_DEBT_USD and col_lt > 0.0:
                hf = col_lt / debt_usd
            else:
                hf = 10.0

            hf_prev = hf

            if debt_usd >= MIN_DEBT_USD and HF_MIN <= hf <= HF_MAX:
                w_eth = (col_q[0] * p0 * lt_vec[0]) / col_lt - (debt_q[0] * p0) / debt_usd
                w_btc = (col_q[1] * p1 * lt_vec[1]) / col_lt - (debt_q[1] * p1) / debt_usd
                ve = day_eth_vol[d]
                vb = day_btc_vol[d]
                var_net = (w_eth * ve) ** 2 + (w_btc * vb) ** 2 + 2.0 * RHO_ETH_BTC * w_eth * w_btc * ve * vb
                sigma_net = np.sqrt(max(var_net, 0.0))

                liq72 = 0
                d_end = min(n_days - 1, d + 3)
                for dd in range(d + 1, d_end + 1):
                    if liq_days[dd] == 1:
                        liq72 = 1
                        break

                if row < max_rows:
                    out_uid[row] = u
                    out_day[row] = d
                    out_hf[row] = hf
                    out_col[row] = col_usd
                    out_debt[row] = debt_usd
                    out_allo[row] = allo
                    out_sigma[row] = sigma_net
                    out_liq72[row] = liq72
                    row += 1

    return (
        out_uid[:row],
        out_day[:row],
        out_hf[:row],
        out_col[:row],
        out_debt[:row],
        out_allo[:row],
        out_sigma[:row],
        out_liq72[:row],
    )


def main():
    t0 = time.perf_counter()
    prices = load_or_fetch_prices()
    events = decode_v3_logs()

    prices["day_ts"] = (prices["ts"] // 86400) * 86400
    daily_p = (
        prices.groupby("day_ts", as_index=False)
        .last()
        .sort_values("day_ts")
        .reset_index(drop=True)
    )
    day0 = int(daily_p["day_ts"].iloc[0])
    n_days = len(daily_p)

    ev_day = ((events["ts"].to_numpy(dtype=np.int64) - day0) // 86400).astype(np.int32)
    valid = (ev_day >= 0) & (ev_day < n_days)
    events = events.loc[valid].reset_index(drop=True)
    ev_day = ev_day[valid]

    codes, _ = pd.factorize(events["user"], sort=False)
    changes = np.flatnonzero(np.diff(codes) != 0) + 1
    user_starts = np.concatenate(([0], changes)).astype(np.int64)
    user_ends = np.concatenate((changes, [len(events)])).astype(np.int64)

    print(f"Replay Numba sur {len(user_starts):,} utilisateurs et {n_days:,} jours...")
    uid, day, hf, col, debt, allo, sigma, liq72 = replay_users_daily(
        user_starts,
        user_ends,
        ev_day,
        events["ev_type"].to_numpy(dtype=np.int8),
        events["asset_id"].to_numpy(dtype=np.int8),
        events["amount"].to_numpy(dtype=np.float64),
        events["debt_asset_id"].to_numpy(dtype=np.int8),
        events["debt_amount"].to_numpy(dtype=np.float64),
        daily_p["eth_price"].to_numpy(dtype=np.float64),
        daily_p["btc_price"].to_numpy(dtype=np.float64),
        daily_p["vol_eth_72h"].to_numpy(dtype=np.float64),
        daily_p["vol_btc_72h"].to_numpy(dtype=np.float64),
        LT_VEC,
        n_days,
    )

    if len(uid) == 15_000_000:
        print("ATTENTION : plafond max_rows (15M) atteint, augmente max_rows.")

    panel = pd.DataFrame(
        {
            "user_id": uid,
            "day": day,
            "day_ts": daily_p["day_ts"].to_numpy(dtype=np.int64)[day],
            "hf": hf,
            "collateral_usd": col,
            "debt_usd": debt,
            "allostatic_load": allo,
            "sigma_net": sigma,
            "liq_72h": liq72,
        }
    )

    OUT_PANEL.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT_PANEL, index=False)

    base_rate = panel["liq_72h"].mean()
    n_pos = int(panel["liq_72h"].sum())
    elapsed = time.perf_counter() - t0
    print(f"\nPanel Aave v3 sauvegardé : {OUT_PANEL} ({elapsed:.1f} s)")
    print(f"  - Observations (1 <= HF <= 5) : {len(panel):,}")
    print(f"  - Liquidations à 72h (pos)    : {n_pos:,} (taux de base = {base_rate:.5f})")
    print(f"  - Part A_it > 0               : {(panel['allostatic_load'] > 0).mean()*100:.2f}%")


if __name__ == "__main__":
    main()