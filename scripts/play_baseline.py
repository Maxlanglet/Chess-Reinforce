"""Play a match between two agents and save the results.

Usage:
    uv run python scripts/play_baseline.py --agent material --opponent random --pairs 50
    uv run python scripts/play_baseline.py \
        --agent policy:runs/reinforce/20261102-191700/checkpoint_0499.pt \
        --opponent random --pairs 100 --save-pgn

make play ARGS="--agent policy:runs/reinforce/20261102-191700/checkpoint_0499.pt --opponent random --pairs 100"
make play ARGS="--agent policy:runs/reinforce/20261102-191700/checkpoint_0499.pt --opponent policy:runs/reinforce/20261102-191700/checkpoint_0049.pt --save-pgn"
make play ARGS="--agent policy:runs/ppo/20261103-205551/checkpoint_0500.pt --opponent random --pairs 100"
make play ARGS="--agent policy:runs/ppo/20261103-205551/checkpoint_0500.pt --opponent policy:runs/reinforce/20261102-191700/checkpoint_0499.pt --pairs 100 --save-pgn"
make play ARGS="--agent material --opponent policy:runs/ppo/20261103-205551/checkpoint_0500.pt --pairs 50"
"""

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import chess.pgn
import torch
from loguru import logger

from chess_reinforce.agents.factory import AGENT_SPEC_HELP, build_agent
from chess_reinforce.config import get_settings
from chess_reinforce.evaluation.match import PlayedGame, play_match


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", default="material", help=AGENT_SPEC_HELP)
    parser.add_argument("--opponent", default="random", help=AGENT_SPEC_HELP)
    parser.add_argument("--pairs", type=int, default=50, help="Pairs of games (one per colour).")
    parser.add_argument("--max-plies", type=int, default=settings.max_plies)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/matches"))
    parser.add_argument("--save-pgn", action="store_true", help="Also save every game as PGN.")
    parser.add_argument("--opening_plies", type=int, default=0)
    return parser.parse_args()


def label(spec: str) -> str:
    """Short, readable name: 'policy:runs/x/checkpoint_0499.pt' -> 'policy:x/checkpoint_0499'."""
    kind, _, argument = spec.partition(":")
    if not argument.endswith(".pt"):
        return spec
    path = Path(argument)
    return f"{kind}:{path.parent.name}/{path.stem}"


def to_pgn(game: PlayedGame) -> chess.pgn.Game:
    pgn = chess.pgn.Game()
    if not game.opening:
        pgn.setup(game.record.initial_board())  # adds FEN/SetUp headers only for a non-standard start
    pgn.headers.update(White=game.white, Black=game.black, Result=game.record.result)
    node: chess.pgn.GameNode = pgn
    for move in game.opening:
        node = node.add_variation(move)
    if game.opening:
        node.comment = "end of random opening"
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = build_agent(args.agent, seed=args.seed, device=device)
    opponent = build_agent(args.opponent, seed=args.seed + 1, device=device)
    agent_label, opponent_label = label(args.agent), label(args.opponent)

    logger.info("{} vs {}: playing {} games...", agent_label, opponent_label, 2 * args.pairs)
    start = time.perf_counter()
    result, games = play_match(
        agent,
        opponent,
        num_pairs=args.pairs,
        max_plies=args.max_plies,
        agent_label=agent_label,
        opponent_label=opponent_label,
        seed=args.seed,
        opening_plies=args.opening_plies
    )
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
