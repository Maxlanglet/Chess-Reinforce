"""Play every pair of agents against each other and report the Elo difference matrix.

Unlike the ladder (agent vs Stockfish levels), this compares your own agents: policy vs mcts@N, one
checkpoint vs another, with and without search. Every unordered pair plays `pairs` pairs of games (one per
colour, same seed => same openings), and the result is the Elo difference from the first agent's view.

Usage:
    uv run python scripts/play_matrix.py --agents material policy:ckpt.pt mcts:ckpt.pt@100 mcts:ckpt.pt@400 --pairs 25
    uv run python scripts/play_matrix.py --agents mcts:a.pt@100 mcts:b.pt@100 --pairs 10 --save-pgn
"""

import argparse
import itertools
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from loguru import logger

from chess_reinforce.agents.factory import AGENT_SPEC_HELP, build_agent
from chess_reinforce.config import get_settings
from chess_reinforce.evaluation.elo import estimate
from chess_reinforce.evaluation.match import play_match
from chess_reinforce.game import record_to_pgn


def label(spec: str) -> str:
    """Short, readable name: 'mcts:runs/x/checkpoint_0499.pt@100' -> 'mcts@100:x/checkpoint_0499'.
    The sims go next to the agent kind; the run directory becomes the checkpoint's parent."""
    kind, _, argument = spec.partition(":")
    sims = ""
    if "@" in argument:  # 'mcts:runs/x/checkpoint_0499.pt@100': the sims follow the path
        argument, _, sims = argument.partition("@")
        sims = "@" + sims
    if not argument.endswith(".pt"):
        return spec
    path = Path(argument)
    return f"{kind}{sims}:{path.parent.name}/{path.stem}"


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agents", nargs="+", required=True, help=AGENT_SPEC_HELP)
    parser.add_argument("--pairs", type=int, default=25, help="Pairs of games per unordered pair (one per colour).")
    parser.add_argument("--max-plies", type=int, default=settings.max_plies)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--opening-plies", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("results/matches"))
    parser.add_argument("--save-pgn", action="store_true", help="Also save every game as PGN.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.agents) < 2:
        raise SystemExit("need at least two agents to compare")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agents = [build_agent(spec, seed=args.seed, device=device) for spec in args.agents]
    labels = [label(spec) for spec in args.agents]
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d-%H%M%S")

    logger.info("{} agents, {} pairs each, {} games per pair:", len(agents), args.pairs, 2 * args.pairs)
    results: dict[str, dict[str, dict]] = {}
    for (i, name), (j, other) in itertools.combinations(enumerate(labels), 2):
        start = time.perf_counter()
        result, games = play_match(
            agents[i],
            agents[j],
            num_pairs=args.pairs,
            max_plies=args.max_plies,
            agent_label=name,
            opponent_label=other,
            seed=args.seed,
            opening_plies=args.opening_plies,
        )
        elo = estimate(result.wins, result.draws + result.unfinished, result.losses)
        seconds = round(time.perf_counter() - start, 1)
        results[f"{name} vs {other}"] = {"result": {**asdict(result), "score": result.score}, "elo": asdict(elo), "seconds": seconds}
        if args.save_pgn:
            with (output_dir / f"{stem}_{i}_{j}.pgn").open("w") as file:
                for game in games:
                    print(record_to_pgn(game.record, game.white, game.black, game.opening), file=file, end="\n\n")
        logger.info(
            "{:>34} vs {:<34} +{} ={} -{} score {:.1%}, Δ {:+.0f} Elo [{:+.0f}, {:+.0f}]{}",
            name,
            other,
            result.wins,
            result.draws,
            result.losses,
            result.score,
            elo.difference,
            elo.low,
            elo.high,
            " (bound)" if elo.is_bound else "",
        )

    table(logger, labels, results)
    summary = {"config": {**vars(args), "output": str(output_dir)}, "labels": labels, "results": results}
    path = output_dir / f"{stem}.json"
    path.write_text(json.dumps(summary, indent=2))
    logger.info("Saved to {}", path)


def table(logger, labels: list[str], results: dict[str, dict]) -> None:
    """Wins/draws/losses per row, every unordered pair once: the traditional match table.
    Each cell shows the row agent's record; mirrored pairs are not replayed."""
    names = [label(name) for name in labels]
    width = max(len(name) for name in names) + 2
    logger.info("\n{}", " " * width + "".join(f"{other:>{width}}" for other in names))
    for name, full in zip(names, labels, strict=True):
        cells = []
        for other, other_full in zip(names, labels, strict=True):
            if name == other:
                cells.append(" " * width)
                continue
            forward = f"{full} vs {other_full}" in results
            pair = results.get(f"{full} vs {other_full}") or results.get(f"{other_full} vs {full}")
            result = pair["result"]  # every unordered pair was played, so pair is never None
            wins, draws, losses = result["wins"], result["draws"], result["losses"]
            if not forward:  # stored from the other agent's view: mirror it
                wins, losses = losses, wins
            cells.append(f"  +{wins} ={draws} -{losses}".rjust(width))
        logger.info("{:<{}}{}", name, "", "".join(cells))


if __name__ == "__main__":
    main()
