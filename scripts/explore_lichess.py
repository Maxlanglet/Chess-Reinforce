"""Count what a Lichess file contains, before deciding on the filters.

Games (.pgn, .pgn.zst, .zip): reads headers only (the moves are skipped, not parsed).
Evaluations (.jsonl, .jsonl.zst): reads the deepest evaluation of each position, with every depth kept to see the distribution.
Both straight from the compressed file. Throwaway exploration for Phase S2; the real readers and filters live in supervised/sources.py.

Usage:
    uv run python scripts/explore_lichess.py data/raw/lichess_db_standard_rated_2018-06.pgn.zst --limit 100000
    uv run python scripts/explore_lichess.py data/raw/lichess_db_eval.jsonl.zst --limit 1000000
    uv run python scripts/explore_lichess.py data/raw/lichess_db_eval.jsonl.zst --limit 1000000 --no-validate
"""

import argparse
import time
from collections import Counter
from pathlib import Path

import chess.pgn

from chess_reinforce.supervised.config import DataConfig
from chess_reinforce.supervised.sources import EvalStats, iter_evals, open_text, speed

SPEEDS = ["ultrabullet", "bullet", "blitz", "rapid", "classical", "correspondence"]
THRESHOLDS = [1800, 2000, 2200, 2400]
SPEED_SETS = {"rapid+": {"rapid", "classical"}, "blitz+": {"blitz", "rapid", "classical"}}
DEPTH_THRESHOLDS = [15, 20, 25, 30, 40]
CP_BUCKETS = [50, 100, 300, 1000]  # |cp| upper bounds, from White's point of view


def rating(value: str) -> int | None:
    return int(value) if value.isdigit() else None


def percent(count: int, total: int) -> str:
    return f"{count:>11,}  {count / total:6.1%}" if total else f"{count:>11,}"


def explore_games(path: Path, limit: int) -> None:
    speeds: Counter[str] = Counter()
    terminations: Counter[str] = Counter()
    results: Counter[str] = Counter()
    min_ratings: Counter[int] = Counter()  # the lower of the two ratings, in buckets of 100
    missing_rating = 0
    survivors: Counter[tuple[int, str]] = Counter()  # (threshold, speed set) -> games passing the header filters

    start = time.perf_counter()
    seen = 0
    with open_text(path) as text:
        while seen < limit and (headers := chess.pgn.read_headers(text)) is not None:
            chess.pgn.skip_game(text)  # read_headers stops at the moves; skip them without parsing
            seen += 1

            game_speed = speed(headers.get("TimeControl", "-"))
            termination = headers.get("Termination", "?")
            speeds[game_speed] += 1
            terminations[termination] += 1
            results[headers.get("Result", "?")] += 1

            white, black = rating(headers.get("WhiteElo", "?")), rating(headers.get("BlackElo", "?"))
            if white is None or black is None:
                missing_rating += 1
                continue
            lower = min(white, black)
            min_ratings[lower // 100 * 100] += 1

            if termination != "Normal":
                continue
            for threshold in THRESHOLDS:
                for name, allowed in SPEED_SETS.items():
                    if lower >= threshold and game_speed in allowed:
                        survivors[threshold, name] += 1
    seconds = time.perf_counter() - start

    print(f"{seen:,} games in {seconds:.1f} s ({seen / seconds:,.0f} games/s, headers only)\n")

    print("Speed (base + 40 x increment):")
    for name in SPEEDS:
        print(f"  {name:<16}{percent(speeds[name], seen)}")

    print("\nTermination:")
    for name, count in terminations.most_common():
        print(f"  {name:<16}{percent(count, seen)}")

    print("\nResult:")
    for name, count in results.most_common():
        print(f"  {name:<16}{percent(count, seen)}")

    print(f"\nMissing rating: {percent(missing_rating, seen)}")
    print("Lower of the two ratings:")
    for bucket in sorted(min_ratings):
        print(f"  {bucket:>4}-{bucket + 99:<11}{percent(min_ratings[bucket], seen)}")

    print("\nKept by the header filters (both ratings >= threshold, Termination Normal; plies not checked):")
    print(f"  {'threshold':<10}" + "".join(f"{name:>22}" for name in SPEED_SETS))
    for threshold in THRESHOLDS:
        print(f"  {threshold:<10}" + "".join(f"{percent(survivors[threshold, name], seen):>22}" for name in SPEED_SETS))


def explore_evals(path: Path, limit: int, validate: bool) -> None:
    depths: Counter[int] = Counter()  # deepest evaluation, in buckets of 5; mates apart
    at_least: Counter[int] = Counter()  # depth threshold -> positions at or above it
    kinds: Counter[str] = Counter()
    to_move: Counter[str] = Counter()
    cp_sizes: Counter[str] = Counter()

    stats = EvalStats()
    start = time.perf_counter()
    for position in iter_evals(path, DataConfig(min_eval_depth=0), stats, validate):
        kinds["mate" if position.white_mate is not None else "cp"] += 1
        to_move["White" if position.fen.split()[1] == "w" else "Black"] += 1
        if position.white_cp is not None:
            depths[position.depth // 5 * 5] += 1
            size = abs(position.white_cp)
            cp_sizes[next((f"< {bound}" for bound in CP_BUCKETS if size < bound), f">= {CP_BUCKETS[-1]}")] += 1
        for threshold in DEPTH_THRESHOLDS:
            at_least[threshold] += position.depth >= threshold
        if stats.seen >= limit:
            break
    seconds = time.perf_counter() - start

    mode = "validated: FEN parsed, best move checked" if validate else "not validated"
    print(f"{stats.seen:,} positions in {seconds:.1f} s ({stats.seen / seconds:,.0f} positions/s, {mode})\n")
    print(stats.summary())
    kept = stats.kept

    print("\nScore:")
    for name, count in kinds.most_common():
        print(f"  {name:<16}{percent(count, kept)}")

    print("\nSide to move:")
    for name, count in to_move.most_common():
        print(f"  {name:<16}{percent(count, kept)}")

    print("\nDeepest depth (centipawn evaluations; mates are reported at their own depths):")
    for bucket in sorted(depths):
        print(f"  {bucket:>3}-{bucket + 4:<12}{percent(depths[bucket], kept)}")

    print("\nKept at min_eval_depth (mates included):")
    for threshold in DEPTH_THRESHOLDS:
        print(f"  >= {threshold:<13}{percent(at_least[threshold], kept)}")

    print("\n|cp| from White's view (how many positions are balanced, how many are decided):")
    for name in [f"< {bound}" for bound in CP_BUCKETS] + [f">= {CP_BUCKETS[-1]}"]:
        print(f"  {name:<16}{percent(cp_sizes[name], kept)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--limit", type=int, default=100_000, help="Stop after this many games or positions.")
    parser.add_argument("--no-validate", action="store_true", help="Evaluations only: skip building the board (faster, fewer checks).")
    args = parser.parse_args()

    if ".jsonl" in args.path.suffixes:
        explore_evals(args.path, args.limit, validate=not args.no_validate)
    else:
        explore_games(args.path, args.limit)


if __name__ == "__main__":
    main()
