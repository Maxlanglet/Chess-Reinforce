"""Phase S3 on a whole file: every training record of iter_weighted_positions, counted per split, with the time and memory it takes.
Nothing is written: this checks the pipeline at full scale before S4 stores its output.

Usage:
    uv run python scripts/summarise_positions.py "/media/max/Nouveau nom/data/raw/lichess_db_standard_rated_2018-06.pgn.zst"
    uv run python scripts/summarise_positions.py <file> --limit 1000000 --set data.workers=11
"""

import argparse
import resource
import time
from pathlib import Path

from loguru import logger

from chess_reinforce.supervised.config import load_config
from chess_reinforce.supervised.deduplication import PositionStats, iter_weighted_positions
from chess_reinforce.supervised.sources import FilterStats


def peak_memory_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2  # kilobytes on Linux; this process only, not the workers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/supervised_small.toml"))
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Config override, e.g. data.dedup_plies=16.")
    parser.add_argument("--limit", type=int, default=None, help="Games read (about 2% are kept); the whole file by default.")
    parser.add_argument("--log-every", type=int, default=2_000_000, help="Records between progress lines.")
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    data = config.data
    logger.info("dedup_plies={} dedup_weight={} skip_plies={} workers={} seed={}", data.dedup_plies, data.dedup_weight, data.skip_plies, data.workers, config.seed)

    stats, position_stats = FilterStats(), PositionStats()
    start = time.perf_counter()
    records = 0
    for records, _ in enumerate(iter_weighted_positions(args.path, data, config.seed, stats, args.limit, position_stats), start=1):
        if records % args.log_every == 0:
            elapsed = time.perf_counter() - start
            logger.info("{:>12,} records | {:>11,} games read | {:6.0f} s | {:>8,.0f} records/s | {:.1f} GB", records, stats.seen, elapsed, records / elapsed, peak_memory_gb())
    elapsed = time.perf_counter() - start

    positions = sum(s.positions for s in position_stats.splits.values())
    logger.info("{:,} records from {:,} positions in {:.0f} s ({:,.0f} positions/s), peak memory of the main process {:.1f} GB", records, positions, elapsed, positions / elapsed, peak_memory_gb())
    logger.info("Per split:\n{}", position_stats.summary())
    logger.info("Filter counts:\n{}", stats.summary())


if __name__ == "__main__":
    main()
