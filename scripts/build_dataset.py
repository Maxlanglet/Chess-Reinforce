"""Phase S4: every training record of a Lichess file written as shards (data/shards/<name>/<split>/shard_XXXX/), with a manifest.

Usage:
    uv run python scripts/build_dataset.py "/media/max/Nouveau nom/data/raw/lichess_db_standard_rated_2018-06.pgn.zst" --name 2018-06
    uv run python scripts/build_dataset.py <file> --name test-1M --limit 1000000 --set data.shard_size=100000
"""

import argparse
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, get_args

from loguru import logger

from chess_reinforce.environment.encoding import NUM_PLANES
from chess_reinforce.supervised.config import SupervisedConfig, load_config
from chess_reinforce.supervised.data_preparation import Split
from chess_reinforce.supervised.dataset import FORMAT_VERSION
from chess_reinforce.supervised.deduplication import PositionStats, iter_weighted_positions
from chess_reinforce.supervised.shard_writer import ShardWriter
from chess_reinforce.supervised.sources import FilterStats


def build_dataset(path: Path, config: SupervisedConfig, out: Path, limit: int | None = None, log_every: int = 2_000_000) -> dict[str, Any]:
    """Writes the shards of every split, then the manifest, last: a directory without a manifest is not a dataset."""
    writers = {split: ShardWriter(out / split, config.data.shard_size) for split in get_args(Split)}
    stats, position_stats = FilterStats(), PositionStats()
    start = time.perf_counter()
    records = 0
    for records, (split, record) in enumerate(iter_weighted_positions(path, config.data, config.seed, stats, limit, position_stats), start=1):
        writers[split].add(record)
        if records % log_every == 0:
            elapsed = time.perf_counter() - start
            logger.info("{:>12,} records | {:>11,} games read | {:6.0f} s | {:>8,.0f} records/s", records, stats.seen, elapsed, records / elapsed)
    shards = {split: writer.close() for split, writer in writers.items()}
    elapsed = time.perf_counter() - start

    manifest = {
        "format_version": FORMAT_VERSION,
        "num_planes": NUM_PLANES,
        "source": [str(path)],
        "seed": config.seed,
        "limit": limit,
        "data": config.data.model_dump(mode="json"),
        "splits": {split: {"shards": [asdict(s) for s in infos], "stats": asdict(position_stats.splits[split])} for split, infos in shards.items()},
    }
    tmp = out / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.rename(out / "manifest.json")

    size = sum(p.stat().st_size for p in out.rglob("*.npy"))
    logger.info("{:,} records in {:.0f} s ({:,.0f} records/s), {:.2f} GB on disk, {:.0f} bytes per record", records, elapsed, records / elapsed, size / 1e9, size / max(records, 1))
    logger.info("Per split:\n{}", position_stats.summary())
    logger.info("Filter counts:\n{}", stats.summary())
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--name", required=True, help="Dataset directory under data.dataset_dir, e.g. 2018-06.")
    parser.add_argument("--config", type=Path, default=Path("configs/supervised_small.toml"))
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Config override, e.g. data.shard_size=100000.")
    parser.add_argument("--limit", type=int, default=None, help="Games read (about 2% are kept); the whole file by default.")
    parser.add_argument("--log-every", type=int, default=2_000_000, help="Records between progress lines.")
    parser.add_argument("--force", action="store_true", help="Delete an existing dataset with the same name first.")
    args = parser.parse_args()

    config = load_config(args.config, args.overrides)
    out = config.data.dataset_dir / args.name
    if out.exists() and any(out.iterdir()):
        if not args.force:
            raise SystemExit(f"{out} already exists (complete or from a crashed build); use --force to replace it")
        shutil.rmtree(out)
    build_dataset(args.path, config, out, args.limit, args.log_every)


if __name__ == "__main__":
    main()
