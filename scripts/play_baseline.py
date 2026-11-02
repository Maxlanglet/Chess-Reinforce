"""Play MaterialAgent against RandomAgent and save the results.

Usage:
    uv run python scripts/play_baseline.py --pairs 50 --save-pgn
"""

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import chess.pgn
from loguru import logger

from chess_reinforce.agents.material_agent import MaterialAgent
from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.config import get_settings
from chess_reinforce.evaluation.match import PlayedGame, play_match


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Baseline match: material vs random.")
    parser.add_argument("--pairs", type=int, default=50, help="Pairs of games (one per colour).")
    parser.add_argument("--max-plies", type=int, default=settings.max_plies)
    parser.add_argument("--depth", type=int, default=2, help="MaterialAgent search depth.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/baseline"))
    parser.add_argument("--save-pgn", action="store_true", help="Also save every game as PGN.")
    return parser.parse_args()


def to_pgn(game: PlayedGame) -> chess.pgn.Game:
    pgn = chess.pgn.Game()
    pgn.headers.update(White=game.white, Black=game.black, Result=game.record.result)
    node: chess.pgn.GameNode = pgn
    for move in game.record.moves:
        node = node.add_variation(move)
    return pgn


def save_results(output_dir: Path, summary: dict[str, Any], games: list[PlayedGame], save_pgn: bool) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d-%H%M%S")
    summary_path = output_dir / f"{stem}.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    if save_pgn:
        with (output_dir / f"{stem}.pgn").open("w") as file:
            for game in games:
                print(to_pgn(game), file=file, end="\n\n")
    return summary_path


def main() -> None:
    args = parse_args()
    agent = MaterialAgent(max_depth=args.depth, seed=args.seed)
    opponent = RandomAgent(seed=args.seed + 1)

    logger.info("Playing {} games...", 2 * args.pairs)
    start = time.perf_counter()
    result, games = play_match(agent, opponent, num_pairs=args.pairs, max_plies=args.max_plies)
    elapsed = time.perf_counter() - start

    summary = {
        "config": {**vars(args), "output": str(args.output)},
        "result": {**asdict(result), "score": result.score},
        "total_seconds": round(elapsed, 2),
        "seconds_per_game": round(elapsed / result.games, 4),
    }
    path = save_results(args.output, summary, games, args.save_pgn)
    logger.info(
        "{} vs {}: +{} ={} -{} (unfinished {}), score {:.1%}. Saved to {}",
        result.agent,
        result.opponent,
        result.wins,
        result.draws,
        result.losses,
        result.unfinished,
        result.score,
        path,
    )


if __name__ == "__main__":
    main()
