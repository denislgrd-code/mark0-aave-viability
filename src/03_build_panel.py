from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

# --- CONFIGURATION ---
EVENTS_PATH = Path("data/processed/aave_events_clean.parquet")
PRICES_PATH = Path("data/raw/prices_1h.csv")
OUT_PATH = Path("data/processed/panel_daily.parquet")

# Paramètres structurels figés (Éq. 2)
TAU_DAYS = 14.0
H0_TENSION = 1.25
MIN_DEBT_USD = 100.0

# Mapping actifs : 0=WETH, 1=WBTC, 2=USDC, 3=USDT, 4=DAI
ASSET_TO_ID = {"WETH": 0, "WBTC": 1, "USDC": 2, "USDT": 3, "DAI": 4}
LT_ARR = np.array([0.825, 0.75, 0.85, 0.0, 0.80], dtype=np.float64)
EVENT_TO_ID = {"Deposit": 0, "Withdraw": 1, "Borrow": 2, "Repay": 3, "LiquidationCall": 4}


@njit
def replay_and_snapshot(
    ev_day, ev_user, ev_type, ev_asset, ev_amount,
    n_users, n_days, day_prices, lt_arr,
    tau_days, h0_tension, min_debt_usd
):
    """
    Rejoue chronologiquement Aave v2 et génère le panel quotidien avec
    l'exposition nette (collatéral LT - dette) sur WETH et WBTC.
    """
    coll = np.zeros((n_users, 5), dtype=np.float64)
    debt = np.zeros((n_users, 5), dtype=np.float64)
    allo = np.zeros(n_users, dtype=np.float64)
    last_day_allo = np.zeros(n_users, dtype=np.int32)
    liq_day_flag = np.zeros((n_users, n_days), dtype=np.uint8)

    n_events = len(ev_day)
    for k in range(n_events):
        if ev_type[k] == 4:
            d = ev_day[k]
            if 0 <= d < n_days:
                liq_day_flag[ev_user[k], d] = 1

    max_rows = 12_000_000
    out_day = np.empty(max_rows, dtype=np.int32)
    out_user = np.empty(max_rows, dtype=np.int32)
    out_C = np.empty(max_rows, dtype=np.float64)
    out_D = np.empty(max_rows, dtype=np.float64)
    out_W = np.empty(max_rows, dtype=np.float64)
    out_HF = np.empty(max_rows, dtype=np.float64)
    out_A = np.empty(max_rows, dtype=np.float64)
    out_liq24 = np.empty(max_rows, dtype=np.uint8)
    out_liq72 = np.empty(max_rows, dtype=np.uint8)
    out_net_eth = np.empty(max_rows, dtype=np.float32)
    out_net_wbtc = np.empty(max_rows, dtype=np.float32)
    row_idx = 0

    ev_ptr = 0

    for d in range(n_days):
        p = day_prices[d]

        while ev_ptr < n_events and ev_day[ev_ptr] <= d:
            u = ev_user[ev_ptr]
            et = ev_type[ev_ptr]
            a = ev_asset[ev_ptr]
            amt = ev_amount[ev_ptr]

            c_tot = 0.0
            c_lt = 0.0
            d_tot = 0.0
            for j in range(5):
                val_c = coll[u, j] * p[j]
                c_tot += val_c
                c_lt += val_c * lt_arr[j]
                d_tot += debt[u, j] * p[j]

            hf_prev = c_lt / d_tot if d_tot > 1.0 else 99.0

            dt = d - last_day_allo[u]
            if dt > 0:
                allo[u] *= np.exp(-dt / tau_days)
                last_day_allo[u] = d

            if et == 0:  # Deposit
                coll[u, a] += amt
                if hf_prev < h0_tension and c_tot > 1.0:
                    allo[u] += (amt * p[a]) / (c_tot + amt * p[a])
            elif et == 1:  # Withdraw
                coll[u, a] = max(0.0, coll[u, a] - amt)
            elif et == 2:  # Borrow
                debt[u, a] += amt
            elif et == 3:  # Repay
                debt[u, a] = max(0.0, debt[u, a] - amt)
                if hf_prev < h0_tension and c_tot > 1.0:
                    allo[u] += (amt * p[a]) / c_tot
            elif et == 4:  # LiquidationCall
                coll[u, a] = max(0.0, coll[u, a] - amt)

            ev_ptr += 1

        for u in range(n_users):
            d_tot = 0.0
            for j in range(5):
                d_tot += debt[u, j] * p[j]

            if d_tot >= min_debt_usd:
                c_tot = 0.0
                c_lt = 0.0
                for j in range(5):
                    val_c = coll[u, j] * p[j]
                    c_tot += val_c
                    c_lt += val_c * lt_arr[j]

                if c_lt > 1.0:
                    dt = d - last_day_allo[u]
                    if dt > 0:
                        allo[u] *= np.exp(-dt / tau_days)
                        last_day_allo[u] = d

                    w_val = c_lt - d_tot
                    hf_val = c_lt / d_tot

                    # Exposition nette du Health Factor à WETH et WBTC (long > 0, short < 0)
                    net_eth = (coll[u, 0] * p[0] * lt_arr[0]) / c_lt - (debt[u, 0] * p[0]) / d_tot
                    net_wbtc = (coll[u, 1] * p[1] * lt_arr[1]) / c_lt - (debt[u, 1] * p[1]) / d_tot

                    l24 = 1 if (d + 1 < n_days and liq_day_flag[u, d + 1] == 1) else 0
                    l72 = 0
                    for step in range(1, 4):
                        if d + step < n_days and liq_day_flag[u, d + step] == 1:
                            l72 = 1
                            break

                    if row_idx < max_rows:
                        out_day[row_idx] = d
                        out_user[row_idx] = u
                        out_C[row_idx] = c_tot
                        out_D[row_idx] = d_tot
                        out_W[row_idx] = w_val
                        out_HF[row_idx] = min(hf_val, 20.0)
                        out_A[row_idx] = allo[u]
                        out_liq24[row_idx] = l24
                        out_liq72[row_idx] = l72
                        out_net_eth[row_idx] = net_eth
                        out_net_wbtc[row_idx] = net_wbtc
                        row_idx += 1

    return (
        out_day[:row_idx], out_user[:row_idx], out_C[:row_idx], out_D[:row_idx],
        out_W[:row_idx], out_HF[:row_idx], out_A[:row_idx], out_liq24[:row_idx],
        out_liq72[:row_idx], out_net_eth[:row_idx], out_net_wbtc[:row_idx]
    )


def main():
    print("1/3 Chargement des événements et des prix journaliers...")
    events = pd.read_parquet(EVENTS_PATH)
    prices_1h = pd.read_csv(PRICES_PATH, index_col=0, parse_dates=True)

    prices_1d = prices_1h[["price_ETH", "price_BTC"]].resample("1D").last().ffill()
    dates = prices_1d.index
    n_days = len(dates)

    day_prices = np.ones((n_days, 5), dtype=np.float64)
    day_prices[:, 0] = prices_1d["price_ETH"].values
    day_prices[:, 1] = prices_1d["price_BTC"].values

    t0 = dates[0]
    ev_day = ((events["datetime"].dt.floor("D") - t0).dt.days).values.astype(np.int32)
    user_codes, unique_users = pd.factorize(events["user"])
    ev_user = user_codes.astype(np.int32)
    ev_type = events["event"].map(EVENT_TO_ID).values.astype(np.int8)
    ev_asset = events["asset"].map(ASSET_TO_ID).values.astype(np.int8)
    ev_amount = events["amount"].values.astype(np.float64)

    n_users = len(unique_users)
    print(f"2/3 Replay Numba ({len(events):,} événements, {n_users:,} utilisateurs, {n_days:,} jours)...")

    res = replay_and_snapshot(
        ev_day, ev_user, ev_type, ev_asset, ev_amount,
        n_users, n_days, day_prices, LT_ARR,
        TAU_DAYS, H0_TENSION, MIN_DEBT_USD
    )

    panel = pd.DataFrame({
        "date": dates[res[0]],
        "user_id": res[1],
        "C_usd": res[2],
        "D_usd": res[3],
        "W_usd": res[4],
        "HF": res[5],
        "A_allo": res[6],
        "liq_24h": res[7],
        "liq_72h": res[8],
        "net_eth": res[9],
        "net_wbtc": res[10],
    })

    panel.to_parquet(OUT_PATH, index=False)
    print(f"\n3/3 Terminé ! Panel mis à jour ({len(panel):,} lignes) dans {OUT_PATH}")

    valid = panel[(panel["HF"] >= 1.0) & (panel["HF"] <= 5.0)]
    net_vol = valid["net_eth"] + valid["net_wbtc"]
    print(f"Positions nettes LONG crypto  (net > +0.05) : {(net_vol > 0.05).mean():.1%}")
    print(f"Positions nettes SHORT crypto (net < -0.05) : {(net_vol < -0.05).mean():.1%}")
    print(f"Positions neutres / stable    (|net| <= 0.05): {(net_vol.abs() <= 0.05).mean():.1%}")


if __name__ == "__main__":
    main()