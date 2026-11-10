"""How fast the Lichess games pipeline runs, and how it scales with worker processes.

Every run reads the same first --limit games:
  reader only     decompress, split into games, check headers (the ceiling: no number of workers can beat it)
  single process  iter_filtered_games plus the work, in this process (the reference)
  N workers       map_filtered_games: same games and counts, checked against the reference
The work per kept game is --work: "plies" (parsing only) or "encode" (Phase S3 preview: encode_board and the
legal move indices for every position).

Usage:
    uv run python scripts/benchmark_sources.py "/media/max/Nouveau nom/data/raw/lichess_db_standard_rated_2018-06.pgn.zst" --limit 1000000
    uv run python scripts/benchmark_sources.py "/media/max/Nouveau nom/data/raw/lichess_db_standard_rated_2018-06.pgn.zst" --work plies --workers 1 4 11
"""

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import chess.pgn
from loguru import logger

from chess_reinforce.environment.encoding import encode_board, move_to_index
from chess_reinforce.supervised.config import DataConfig
from chess_reinforce.supervised.parallel import map_filtered_games, prefiltered
from chess_reinforce.supervised.sources import FilterStats, iter_filtered_games, open_text


def plies(game: chess.pgn.Game) -> int:
    return sum(1 for _ in game.mainline_moves())


def encode(game: chess.pgn.Game) -> int:
    """Phase S3 preview: replay the game and encode every position before its move. Returns the number of positions."""
    board = game.board()
    positions = 0
    for move in game.mainline_moves():
        encode_board(board)
        [move_to_index(legal, board.turn) for legal in board.legal_moves]
        board.push(move)
        positions += 1
    return positions


WORK: dict[str, Callable[[chess.pgn.Game], int]] = {"plies": plies, "encode": encode}


def reader_only(path: Path, config: DataConfig, limit: int) -> float:
    stats = FilterStats()
    start = time.perf_counter()
    with open_text(path) as text:
        for _ in prefiltered(text, config, stats, limit):
            pass
    return time.perf_counter() - start


def single_process(path: Path, config: DataConfig, work: Callable[[chess.pgn.Game], int], limit: int) -> tuple[float, int, FilterStats]:
    stats = FilterStats()
    start = time.perf_counter()
    positions = sum(work(game) for game in iter_filtered_games(path, config, stats, limit))
    return time.perf_counter() - start, positions, stats


def with_workers(path: Path, config: DataConfig, work: Callable[[chess.pgn.Game], int], workers: int, chunk_size: int, limit: int) -> tuple[float, int, FilterStats]:
    stats = FilterStats()
    start = time.perf_counter()
    positions = sum(map_filtered_games(path, config, work, workers, stats, chunk_size, limit))
    return time.perf_counter() - start, positions, stats


def report(name: str, seconds: float, games: int, positions: int, reference: float | None) -> None:
    speedup = f"{reference / seconds:5.2f}x" if reference else "     -"
    logger.info("{:<16} {:7.1f} s | {:>9,.0f} games/s | {:>9,.0f} positions/s | speed-up {}", name, seconds, games / seconds, positions / seconds, speedup)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--limit", type=int, default=1_000_000, help="Games read by every run.")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 6, 8, 11])
    parser.add_argument("--chunk-size", type=int, default=200, help="Kept games per chunk: keep chunks well above the worker count.")
    parser.add_argument("--work", choices=WORK, default="encode")
    args = parser.parse_args()
    config, work = DataConfig(), WORK[args.work]

    reader_only(args.path, config, args.limit)  # warm-up: puts the file's start into the OS page cache
    report("reader only", reader_only(args.path, config, args.limit), args.limit, 0, None)

    seconds, positions, reference_stats = single_process(args.path, config, work, args.limit)
    report("single process", seconds, args.limit, positions, None)
    reference = seconds
    logger.info("{} kept games, about {} chunks of {}", reference_stats.kept, reference_stats.kept // args.chunk_size + 1, args.chunk_size)

    for workers in args.workers:
        seconds, worker_positions, stats = with_workers(args.path, config, work, workers, args.chunk_size, args.limit)
        if stats != reference_stats or worker_positions != positions:
            raise RuntimeError(f"{workers} workers disagree with the single process: {stats} vs {reference_stats}")
        report(f"{workers} workers", seconds, args.limit, positions, reference)

    logger.info("Filter counts:\n{}", reference_stats.summary())


if __name__ == "__main__":
    main()
