import asyncio
from pathlib import Path

import hypersync
from hypersync import BlockField, LogField
import pandas as pd

import os

# --- CONFIGURATION ---
API_TOKEN = ""HYPERSYNC_API_TOKEN""

AAVE_V2_POOL = "0x7d2768de32b0b80b7a3454c06bdac94a69ddc7a9"
TOPICS = [
    "0xde6857219544bb5b7746f48ed30be6386fefc61b2f864cacf559893bf50fd951",  # Deposit
    "0x3115d1449a7b732c986cba18244e897a450f61e1bb8d589cd2e69e6c8924f9f7",  # Withdraw
    "0xc6a898309e823ee50bac64e45ca8adba6690e99e7841c45d754e2a38e9019d9b",  # Borrow
    "0x4cdde6e09bb755c9a5589ebaec640bbfedff1362d4b255ebf8339782b9942faa",  # Repay
    "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286",  # LiquidationCall
]

# Blocs Ethereum couvrant du 1er janv. 2021 (~11 565 019) au 31 déc. 2024 (~21 525 891)
FROM_BLOCK = 11_565_000
TO_BLOCK = 21_526_000
OUT_DIR = Path("data/raw/aave_v2_parquet")


async def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    client = hypersync.HypersyncClient(
        hypersync.ClientConfig(
            url="https://eth.hypersync.xyz",
            api_token=API_TOKEN,
        )
    )

    query = hypersync.Query(
        from_block=FROM_BLOCK,
        to_block=TO_BLOCK,
        logs=[
            hypersync.LogSelection(
                address=[AAVE_V2_POOL],
                topics=[TOPICS],
            )
        ],
        field_selection=hypersync.FieldSelection(
            block=[BlockField.NUMBER, BlockField.TIMESTAMP],
            log=[
                LogField.BLOCK_NUMBER,
                LogField.LOG_INDEX,
                LogField.TRANSACTION_HASH,
                LogField.TOPIC0,
                LogField.TOPIC1,
                LogField.TOPIC2,
                LogField.TOPIC3,
                LogField.DATA,
            ],
        ),
    )

    config = hypersync.StreamConfig(hex_output=hypersync.HexOutput.PREFIXED)

    print("Téléchargement des 5 événements Aave v2 (2021–2024) via HyperSync...")
    await client.collect_parquet(str(OUT_DIR), query, config)

    logs = pd.read_parquet(OUT_DIR / "logs.parquet")
    blocks = pd.read_parquet(OUT_DIR / "blocks.parquet")
    print(f"\nTerminé ! {len(logs):,} événements Aave v2 sauvegardés dans {OUT_DIR}")
    print(f"Blocs associés : {len(blocks):,}")
    print(logs["topic0"].value_counts())


if __name__ == "__main__":
    asyncio.run(main())