import argparse
import asyncio
import os
import shutil
import time
from pathlib import Path

import hypersync
from hypersync import (
    BlockField,
    ClientConfig,
    FieldSelection,
    HexOutput,
    LogField,
    LogSelection,
    Query,
    StreamConfig,
)

# --- CONFIGURATION AAVE V3 ETHEREUM ---
HYPERSYNC_URL = "https://eth.hypersync.xyz"
AAVE_V3_POOL = "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2"
START_BLOCK = 16_496_800  # Déploiement Aave v3 Ethereum (janv. 2023)
OUT_DIR = Path("data/raw/aave_v3_parquet")

TOPICS_RESERVE_FILTERED = [
    "0x2b627736bca15cd5381dcf80b0bf11fd197d01a037c52b927a881a10fb73ba61",  # Supply
    "0x3115d1449a7b732c986cba18244e897a450f61e1bb8d589cd2e69e6c8924f9f7",  # Withdraw
    "0xb3d084820fb1a9decffb176436bd02558d15fac9b0ddfed8c465bc7359d7dce0",  # Borrow
    "0xa534c8dbe71f871f9f3530e97a74601fea17b426cae02e1c5aee42c96c784051",  # Repay
]
TOPIC_LIQUIDATION = "0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286"

# Les 5 actifs du protocole Mark 0 (filtrés côté serveur sur topic1)
RESERVES_MAINNET = {
    "WETH": "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",
    "WBTC": "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",
    "USDC": "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
    "USDT": "0xdAC17F958D2ee523a2206206994597C13D831ec7",
    "DAI":  "0x6B175474E89094C44Da98b954EedeAC495271d0F",
}


def pad_topic_address(addr: str) -> str:
    return "0x" + addr.lower().replace("0x", "").rjust(64, "0")


RESERVES_TOPIC1 = [pad_topic_address(a) for a in RESERVES_MAINNET.values()]


def load_token(cli_token: str | None) -> str:
    if cli_token and cli_token.strip():
        return cli_token.strip()

    env_token = os.environ.get("HYPERSYNC_API_TOKEN", "").strip()
    if env_token:
        return env_token

    dotenv_path = Path(".env")
    if dotenv_path.exists():
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "HYPERSYNC_API_TOKEN":
                token = val.strip().strip('"').strip("'")
                if token:
                    return token

    raise RuntimeError(
        "Token HyperSync introuvable. Passe --token \"...\" ou crée un fichier .env."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extraction Aave v3 par tranches avec reprise et gestion du rate limit."
    )
    parser.add_argument("--token", type=str, default=None, help="Token API HyperSync")
    parser.add_argument("--start-block", type=int, default=START_BLOCK)
    parser.add_argument("--end-block", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=250_000, help="Blocs par tranche")
    parser.add_argument("--sleep", type=float, default=2.0, help="Pause (s) entre tranches")
    parser.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    return parser.parse_args()


def build_query(from_block: int, to_block: int) -> Query:
    return Query(
        from_block=from_block,
        to_block=to_block,
        logs=[
            LogSelection(
                address=[AAVE_V3_POOL],
                topics=[TOPICS_RESERVE_FILTERED, RESERVES_TOPIC1],
            ),
            LogSelection(
                address=[AAVE_V3_POOL],
                topics=[[TOPIC_LIQUIDATION]],
            ),
        ],
        field_selection=FieldSelection(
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


async def fetch_chunk_with_retry(
    client: hypersync.HypersyncClient,
    chunk_dir: Path,
    b0: int,
    b1: int,
    max_retries: int = 8,
) -> None:
    config = StreamConfig(hex_output=HexOutput.PREFIXED)
    query = build_query(b0, b1)

    for attempt in range(1, max_retries + 1):
        try:
            if chunk_dir.exists():
                shutil.rmtree(chunk_dir)
            chunk_dir.mkdir(parents=True, exist_ok=True)
            await client.collect_parquet(str(chunk_dir), query, config)
            (chunk_dir / ".done").write_text("ok", encoding="utf-8")
            return
        except Exception as exc:
            wait = min(20 * attempt, 90)
            print(
                f"  [Tentative {attempt}/{max_retries}] Rate limit / erreur ({exc}). "
                f"Pause de {wait}s..."
            )
            await asyncio.sleep(wait)

    raise RuntimeError(f"Échec définitif sur la tranche {b0:,} -> {b1:,}")


async def run(args: argparse.Namespace, token: str) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = hypersync.HypersyncClient(
        ClientConfig(url=HYPERSYNC_URL, bearer_token=token)
    )

    chain_height = await client.get_height()
    to_block = min(args.end_block, chain_height) if args.end_block else chain_height

    chunks = []
    b = args.start_block
    while b < to_block:
        b_next = min(b + args.chunk_size, to_block)
        chunks.append((b, b_next))
        b = b_next

    print(
        f"Aave v3 (5 actifs + liquidations) : blocs {args.start_block:,} -> {to_block:,} "
        f"({len(chunks)} tranches)"
    )

    t0 = time.perf_counter()
    for idx, (b0, b1) in enumerate(chunks, start=1):
        chunk_dir = out_dir / f"chunk_{b0}_{b1}"
        pct = 100.0 * idx / len(chunks)

        if (chunk_dir / ".done").exists():
            print(f"[{idx:02d}/{len(chunks):02d}] ({pct:5.1f}%) {b0:,} -> {b1:,} : déjà présent, ignoré.")
            continue

        t_chunk = time.perf_counter()
        print(f"[{idx:02d}/{len(chunks):02d}] ({pct:5.1f}%) {b0:,} -> {b1:,} ...", flush=True)
        await fetch_chunk_with_retry(client, chunk_dir, b0, b1)

        dt = time.perf_counter() - t_chunk
        size_mb = sum(p.stat().st_size for p in chunk_dir.glob("*.parquet")) / (1024 * 1024)
        print(f"    OK en {dt:.1f}s ({size_mb:.1f} Mo)", flush=True)

        if idx < len(chunks) and args.sleep > 0:
            await asyncio.sleep(args.sleep)

    total_files = list(out_dir.glob("chunk_*/*.parquet"))
    total_mb = sum(p.stat().st_size for p in total_files) / (1024 * 1024)
    print(
        f"\nTerminé en {(time.perf_counter() - t0)/60:.1f} min | "
        f"{len(total_files)} fichiers Parquet | {total_mb:.1f} Mo au total."
    )


def main() -> None:
    args = parse_args()
    token = load_token(args.token)
    asyncio.run(run(args, token))


if __name__ == "__main__":
    main()