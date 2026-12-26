"""Measure an agent's Elo against Stockfish at limited strength (UCI_Elo), level by level.

Levels are played from the lowest up; the ladder stops after the first level where the agent scores 0%.
Keep --time-per-move fixed across all runs: UCI_Elo is calibrated at one time control.

Usage:
    uv run python scripts/stockfish_ladder.py --agent random --levels 1320
    uv run python scripts/stockfish_ladder.py --agent material --levels 1320 1500
    uv run python scripts/stockfish_ladder.py --agent mcts:runs/alphazero/20261109-130210/best.pt@400 --save-pgn
"""

import argparse
import json
import math
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from loguru import logger

from chess_reinforce.agents.factory import AGENT_SPEC_HELP, build_agent
from chess_reinforce.agents.stockfish_agent import DEFAULT_TIME_PER_MOVE, StockfishAgent
from chess_reinforce.config import get_settings
from chess_reinforce.evaluation.elo import EloEstimate, estimate
from chess_reinforce.evaluation.match import MatchResult, PlayedGame, play_match
from chess_reinforce.game import record_to_pgn

DEFAULT_LEVELS = [1320, 1500, 1700, 1900, 2100]
Z_95 = 1.96


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", required=True, help=AGENT_SPEC_HELP)
    parser.add_argument("--levels", type=int, nargs="+", default=DEFAULT_LEVELS, help="UCI_Elo levels to play")
    parser.add_argument("--pairs", type=int, default=25, help="Pairs of games per level (one per colour): 25 pairs = 50 games.")
    parser.add_argument("--time-per-move", type=float, default=DEFAULT_TIME_PER_MOVE, help="Stockfish seconds per move; keep it fixed.")
    parser.add_argument("--max-plies", type=int, default=settings.max_plies, help="Unfinished games count as draws: keep this high.")
    parser.add_argument("--opening-plies", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="Same seed = same openings at every level.")
    parser.add_argument("--output", type=Path, default=Path("results/ladder"))
    parser.add_argument("--save-pgn", action="store_true", help="Also save every game as PGN, one file per level.")
    return parser.parse_args()


def describe(level: int, result: MatchResult, elo: EloEstimate) -> str:
    counts = f"+{result.wins} ={result.draws} -{result.losses} (unfinished {result.unfinished}), score {result.score:.1%}"
    if elo.is_bound:
        side = "≤" if elo.score == 0 else "≥"
        return f"Stockfish {level}: {counts}, Elo {side} ~{level + elo.difference:.0f}"
    return f"Stockfish {level}: {counts}, Elo {level + elo.difference:.0f} [{level + elo.low:.0f}, {level + elo.high:.0f}] (Δ {elo.difference:+.0f})"


def combine(estimates: dict[int, EloEstimate]) -> tuple[float, float] | None:
    """Inverse-variance weighted mean of the anchored ratings, with its 95% half-width.
    Levels at 0% or 100% only give bounds and are left out."""
    weights, ratings = [], []
    for level, elo in estimates.items():
        if elo.is_bound or elo.high == elo.low:
            continue
        sigma = (elo.high - elo.low) / (2 * Z_95)
        weights.append(1 / sigma**2)
        ratings.append(level + elo.difference)
    if not weights:
        return None
    total = sum(weights)
    return sum(w * r for w, r in zip(weights, ratings, strict=True)) / total, Z_95 / math.sqrt(total)


def save_pgn(path: Path, games: list[PlayedGame]) -> None:
    with path.open("w") as file:
        for game in games:
            print(record_to_pgn(game.record, game.white, game.black, game.opening), file=file, end="\n\n")


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = build_agent(args.agent, seed=args.seed, device=device)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d-%H%M%S")

    estimates: dict[int, EloEstimate] = {}
    levels: list[dict[str, Any]] = []
    for level in sorted(args.levels):
        start = time.perf_counter()
        with StockfishAgent(elo=level, time_limit=args.time_per_move) as stockfish:
            result, games = play_match(
                agent,
                stockfish,
                num_pairs=args.pairs,
                max_plies=args.max_plies,
                agent_label=args.agent,
                opponent_label=f"Stockfish {level}",
                seed=args.seed,
                opening_plies=args.opening_plies,
            )
        elo = estimate(result.wins, result.draws + result.unfinished, result.losses)
        estimates[level] = elo
        levels.append({"level": level, "result": {**asdict(result), "score": result.score}, "elo": asdict(elo), "seconds": round(time.perf_counter() - start, 1)})
        logger.info(describe(level, result, elo))

        if args.save_pgn:
            save_pgn(args.output / f"{stem}_{level}.pgn", games)
        if result.score == 0:
            logger.info("0% at {}: the stronger levels are skipped", level)
            break

    combined = combine(estimates)
    if combined is None:
        logger.info("{}: no level between 0% and 100%, so only bounds (see above)", args.agent)
    else:
        logger.info("{}: estimated Elo {:.0f} ± {:.0f}", args.agent, *combined)

    summary = {"config": {**vars(args), "output": str(args.output)}, "levels": levels, "combined": combined}
    path = args.output / f"{stem}.json"
    path.write_text(json.dumps(summary, indent=2))
    logger.info("Saved to {}", path)


if __name__ == "__main__":
    main()
