"""Profile self-play: time one game with the training config, then show where the time goes.

Three views of the same game, from cheapest to most detailed:
    1. timing:    simulations per second, the number every optimisation must improve
    2. breakdown: the cost of each piece of a simulation, measured alone on the game's positions
    3. profilers: cProfile (every call, exact counts) or py-spy (sampling, flame graph)

Usage:
    make profile                                    # timing + breakdown
    make profile ARGS="--cprofile"                  # + cProfile table, saved for snakeviz
    make profile ARGS="--checkpoint runs/alphazero/.../best.pt --max-plies 150"
    make profile ARGS="--games 32 --no-breakdown"   # batched: 32 games share every network call
    make profile-flame                              # py-spy flame graph in results/profile/flame.svg
    uv run snakeviz results/profile/self_play.prof  # browse the cProfile result
"""

import argparse
import cProfile
import pstats
import time
from collections.abc import Callable
from pathlib import Path

import chess
import numpy as np
import torch
from loguru import logger

from chess_reinforce.algorithms.evaluator import NetworkEvaluator
from chess_reinforce.algorithms.mcts import MCTS, select_child, terminal_value
from chess_reinforce.environment.encoding import encode_board, move_to_index
from chess_reinforce.training.alphazero_config import load_config
from chess_reinforce.training.self_play_mcts import SelfPlayGame, play_self_play_games
from chess_reinforce.training.trainer import build_network

OUTPUT_DIR = Path("results/profile")
TYPICAL_GAME_PLIES = 150  # average self-play game length in the small runs, for the per-iteration projection
BREAKDOWN_REPEATS = 20

type Position = tuple[chess.Board, chess.Move]  # a position from the game and the move played from it


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, nargs="?", default=Path("configs/alphazero_small.toml"))
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="e.g. --set mcts.num_simulations=200")
    parser.add_argument("--checkpoint", type=Path, help="alpha_zero weights; random weights by default (same speed, different games)")
    parser.add_argument("--max-plies", type=int, default=80, help="shorter than training to keep the run around a minute")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--games", type=int, default=1, help="games played side by side; their leaves share one network call")
    parser.add_argument("--cprofile", action="store_true", help="run the game under cProfile and print the top functions")
    parser.add_argument("--no-breakdown", action="store_true")
    return parser.parse_args()


def play(searches: list[MCTS], evaluator: NetworkEvaluator, max_plies: int, sampling_plies: int, profile_path: Path | None) -> tuple[list[SelfPlayGame], float]:
    if profile_path is None:
        start = time.perf_counter()
        games = play_self_play_games(searches, evaluator, max_plies, sampling_plies)
        return games, time.perf_counter() - start

    profiler = cProfile.Profile()
    start = time.perf_counter()
    profiler.enable()
    games = play_self_play_games(searches, evaluator, max_plies, sampling_plies)
    profiler.disable()
    seconds = time.perf_counter() - start
    profiler.dump_stats(profile_path)
    return games, seconds


def print_cprofile(profile_path: Path, top: int = 20) -> None:
    """tottime: time inside the function itself. cumtime: including everything it calls."""
    stats = pstats.Stats(str(profile_path)).strip_dirs()
    print(f"\n=== cProfile: top {top} by tottime (own time) ===")
    stats.sort_stats("tottime").print_stats(top)
    print(f"=== cProfile: top {top} by cumtime (with callees) ===")
    stats.sort_stats("cumtime").print_stats(top)


def positions_of(game: SelfPlayGame) -> list[Position]:
    board = chess.Board()
    positions = []
    for move in game.record.moves:
        positions.append((board.copy(), move))  # copy keeps the move stack: repetition checks need it
        board.push(move)
    return positions


def microseconds_per_call(function: Callable[[chess.Board, chess.Move], object], positions: list[Position]) -> float:
    start = time.perf_counter()
    for _ in range(BREAKDOWN_REPEATS):
        for board, move in positions:
            function(board, move)
    return (time.perf_counter() - start) / (BREAKDOWN_REPEATS * len(positions)) * 1e6


def microseconds_per_board(function: Callable[[list[chess.Board]], object], boards: list[chess.Board], batch_size: int) -> float:
    """Cost of a batched call, divided by the boards in it: what one leaf pays when batch_size games share the call."""
    batches = [[boards[(start + offset) % len(boards)] for offset in range(batch_size)] for start in range(0, len(boards), batch_size)]
    start = time.perf_counter()
    for _ in range(BREAKDOWN_REPEATS):
        for batch in batches:
            function(batch)
    return (time.perf_counter() - start) / (BREAKDOWN_REPEATS * len(batches) * batch_size) * 1e6


def breakdown(
    positions: list[Position], network: torch.nn.Module, evaluator: NetworkEvaluator, mcts: MCTS, c_puct: float, ms_per_simulation: float, batch_size: int
) -> None:
    device = next(network.parameters()).device

    def push_pop(board: chess.Board, move: chess.Move) -> None:
        board.push(move)
        board.pop()

    def network_forward(batch: list[chess.Board]) -> None:
        x = torch.from_numpy(np.stack([encode_board(board) for board in batch])).to(device)
        with torch.inference_mode():
            network(x)
        if device.type == "cuda":
            torch.cuda.synchronize()  # CUDA is asynchronous: without this we would only time the kernel launches

    # one searched root per position, so select_child sees realistic visit counts
    roots = {id(board): mcts.search(board) for board, _ in positions}

    components: list[tuple[str, Callable[[chess.Board, chess.Move], object], str]] = [
        ("terminal_value", lambda board, _: terminal_value(board), "once per leaf"),
        ("list(board.legal_moves)", lambda board, _: list(board.legal_moves), "once per leaf (+ inside outcome)"),
        ("encode_board", lambda board, _: encode_board(board), "once per leaf"),
        ("move_to_index (all legal moves)", lambda board, _: [move_to_index(m, board.turn) for m in board.legal_moves], "once per leaf"),
        ("board.push + board.pop", push_pop, "once per tree level"),
        ("select_child", lambda board, _: select_child(roots[id(board)], c_puct), "once per tree level"),
    ]
    batched: list[tuple[str, Callable[[list[chess.Board]], object]]] = [
        (f"encode + network forward, batch {batch_size}", network_forward),
        (f"evaluate_batch (all of it), batch {batch_size}", evaluator.evaluate_batch),
    ]

    def row(name: str, micros: float, called: str) -> None:
        print(f"{name:<44} {micros:>9.1f} {micros / (ms_per_simulation * 1000):>14.0%}   {called}")

    print(f"\n=== Breakdown over {len(positions)} positions (simulation measured at {ms_per_simulation * 1000:.0f} µs) ===")
    print(f"{'component':<44} {'µs/call':>9} {'vs simulation':>14}   called")
    for name, function, called in components:
        row(name, microseconds_per_call(function, positions), called)
    boards = [board for board, _ in positions]
    for name, function in batched:
        row(name, microseconds_per_board(function, boards, batch_size), "once per leaf, µs per board")
    print("Shares are per call: components called once per tree level cost that much times the depth of the path.")
    print(f"Batched rows use the run's mean batch size ({batch_size}); evaluate_batch includes legal moves, encoding and move_to_index.")


def main() -> None:
    args = parse_args()
    overrides = list(args.overrides) + ([f"init_checkpoint='{args.checkpoint}'"] if args.checkpoint else [])
    config = load_config(args.config, overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    network = build_network(config, device).eval()
    evaluator = NetworkEvaluator(network)
    mcts = MCTS(evaluator, config.mcts, seed=args.seed)
    num_simulations = config.mcts.num_simulations
    logger.info("{} | {}x{} network on {} | {} simulations per move", args.config, config.network.num_layers, config.network.channels, device, num_simulations)

    mcts.search(chess.Board(), add_noise=True)  # warm-up: CUDA initialisation and first-call costs stay out of the timing

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    profile_path = OUTPUT_DIR / "self_play.prof" if args.cprofile else None
    searches = [MCTS(evaluator, config.mcts, seed=args.seed + index) for index in range(args.games)]
    calls_before, boards_before = evaluator.calls, evaluator.boards  # leave the warm-up out
    games, seconds = play(searches, evaluator, args.max_plies, config.self_play.sampling_plies, profile_path)
    mean_batch_size = (evaluator.boards - boards_before) / (evaluator.calls - calls_before)

    plies = sum(game.record.num_plies for game in games)
    simulations = plies * num_simulations
    ms_per_simulation = seconds / simulations * 1000
    iteration_seconds = ms_per_simulation / 1000 * num_simulations * TYPICAL_GAME_PLIES * config.self_play.games_per_iteration
    logger.info(
        "{} games, {} plies in {:.1f} s | {:.1f} plies/s | {:,.0f} simulations/s | {:.3f} ms/simulation{}",
        len(games),
        plies,
        seconds,
        plies / seconds,
        simulations / seconds,
        ms_per_simulation,
        " (inflated by cProfile)" if args.cprofile else "",
    )
    logger.info("mean batch size: {:.1f} boards per network call (at most {})", mean_batch_size, args.games)
    logger.info("projection: ~{:.0f} s of self-play per iteration ({} games x {} plies)", iteration_seconds, config.self_play.games_per_iteration, TYPICAL_GAME_PLIES)

    if profile_path is not None:
        print_cprofile(profile_path)
        logger.info("saved {}; browse it with: uv run snakeviz {}", profile_path, profile_path)

    if not args.no_breakdown:
        breakdown(positions_of(games[0]), network, evaluator, mcts, config.mcts.c_puct, ms_per_simulation, max(1, round(mean_batch_size)))


if __name__ == "__main__":
    main()
