"""How often a position at each ply was already seen in an earlier game: where deduplication pays off, and what it costs in memory.

Usage:
    uv run python scripts/measure_duplicates.py "/media/max/Nouveau nom/data/raw/lichess_db_standard_rated_2018-06.pgn.zst" --limit 5000000
"""

import argparse
from collections import Counter
from pathlib import Path

from loguru import logger

from chess_reinforce.supervised.config import DataConfig
from chess_reinforce.supervised.data_preparation import iter_positions, position_key
from chess_reinforce.supervised.sources import FilterStats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--limit", type=int, default=5_000_000, help="Games read; about 2% are kept.")
    parser.add_argument("--max-ply", type=int, default=60, help="Positions from this ply on are not measured.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    stats = FilterStats()
    seen: set[bytes] = set()
    total: Counter[int] = Counter()  # ply -> positions
    repeated: Counter[int] = Counter()  # ply -> positions whose key was already seen

    for _split, positions in iter_positions(args.path, DataConfig(), seed=0, workers=args.workers, stats=stats, limit=args.limit):
        for position in positions:
            if position.ply >= args.max_ply:
                break
            key = position_key(position.planes)
            total[position.ply] += 1
            if key in seen:
                repeated[position.ply] += 1
            else:
                seen.add(key)

    if sum(total.values()) - len(seen) != sum(repeated.values()):  # every position is either new or a repeat
        raise RuntimeError(f"{sum(total.values())} positions, {len(seen)} distinct, but {sum(repeated.values())} repeats counted")

    removed = distinct = 0
    for ply in range(args.max_ply):
        removed += repeated[ply]
        distinct += total[ply] - repeated[ply]
        logger.info(
            "ply {:>3} | {:>9,} positions | {:6.1%} already seen | {:>11,} removed up to here | {:>11,} distinct up to here",
            ply,
            total[ply],
            repeated[ply] / total[ply],
            removed,
            distinct,
        )
    logger.info("{:,} distinct positions in plies 0 to {}", len(seen), args.max_ply - 1)
    logger.info("Filter counts:\n{}", stats.summary())


if __name__ == "__main__":
    main()
