"""Profile self-play: time one game with the training config, then show where the time goes.

Three views of the same game, from cheapest to most detailed:
    1. timing:    simulations per second, the number every optimisation must improve
    2. breakdown: the cost of each piece of a simulation, measured alone on the game's positions
    3. profilers: cProfile (every call, exact counts) or py-spy (sampling, flame graph)

Usage:
    make profile                                    # timing + breakdown
    make profile ARGS="--cprofile"                  # + cProfile table, saved for snakeviz
    make profile ARGS="--checkpoint runs/alphazero/.../best.pt --max-plies 150"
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
import torch
from loguru import logger

from chess_reinforce.algorithms.evaluator import NetworkEvaluator
from chess_reinforce.algorithms.mcts import MCTS, select_child, terminal_value
from chess_reinforce.environment.encoding import encode_board, move_to_index
from chess_reinforce.training.alphazero_config import load_config
from chess_reinforce.training.self_play_mcts import SelfPlayGame, play_self_play_game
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
    parser.add_argument("--cprofile", action="store_true", help="run the game under cProfile and print the top functions")
    parser.add_argument("--no-breakdown", action="store_true")
    return parser.parse_args()


def play(mcts: MCTS, max_plies: int, sampling_plies: int, profile_path: Path | None) -> tuple[SelfPlayGame, float]:
    if profile_path is None:
        start = time.perf_counter()
        game = play_self_play_game(mcts, max_plies, sampling_plies)
        return game, time.perf_counter() - start

    profiler = cProfile.Profile()
    start = time.perf_counter()
    profiler.enable()
    game = play_self_play_game(mcts, max_plies, sampling_plies)
    profiler.disable()
    seconds = time.perf_counter() - start
    profiler.dump_stats(profile_path)
    return game, seconds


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


def breakdown(positions: list[Position], network: torch.nn.Module, evaluator: NetworkEvaluator, mcts: MCTS, c_puct: float, ms_per_simulation: float) -> None:
    device = next(network.parameters()).device

    def push_pop(board: chess.Board, move: chess.Move) -> None:
        board.push(move)
        board.pop()

    def network_forward(board: chess.Board, _: chess.Move) -> None:
        x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(device)
        with torch.inference_mode():
            network(x)
        if device.type == "cuda":
            torch.cuda.synchronize()  # CUDA is asynchronous: without this we would only time the kernel launches

    # one searched root per position, so select_child sees realistic visit counts
    roots = {id(board): mcts.search(board) for board, _ in positions}

    components: list[tuple[str, Callable[[chess.Board, chess.Move], object], str]] = [
        ("terminal_value (outcome claim_draw)", lambda board, _: terminal_value(board), "once per leaf"),
        ("list(board.legal_moves)", lambda board, _: list(board.legal_moves), "once per leaf (+ inside outcome)"),
        ("encode_board", lambda board, _: encode_board(board), "once per leaf"),
        ("move_to_index (all legal moves)", lambda board, _: [move_to_index(m, board.turn) for m in board.legal_moves], "once per leaf"),
        ("network forward, batch 1", network_forward, "once per leaf"),
        ("NetworkEvaluator.evaluate (all of it)", lambda board, _: evaluator.evaluate(board), "once per leaf"),
        ("board.push + board.pop", push_pop, "once per tree level"),
        ("select_child", lambda board, _: select_child(roots[id(board)], c_puct), "once per tree level"),
    ]

    print(f"\n=== Breakdown over {len(positions)} positions (simulation measured at {ms_per_simulation * 1000:.0f} µs) ===")
    print(f"{'component':<40} {'µs/call':>9} {'vs simulation':>14}   called")
    for name, function, called in components:
        micros = microseconds_per_call(function, positions)
        print(f"{name:<40} {micros:>9.1f} {micros / (ms_per_simulation * 1000):>14.0%}   {called}")
    print("Shares are per call: components called once per tree level cost that much times the depth of the path.")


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
    game, seconds = play(mcts, args.max_plies, config.self_play.sampling_plies, profile_path)

    plies = game.record.num_plies
    simulations = plies * num_simulations
    ms_per_simulation = seconds / simulations * 1000
    iteration_seconds = ms_per_simulation / 1000 * num_simulations * TYPICAL_GAME_PLIES * config.self_play.games_per_iteration
    logger.info(
        "{} plies in {:.1f} s | {:.1f} plies/s | {:,.0f} simulations/s | {:.3f} ms/simulation{}",
        plies,
        seconds,
        plies / seconds,
        simulations / seconds,
        ms_per_simulation,
        " (inflated by cProfile)" if args.cprofile else "",
    )
    logger.info("projection: ~{:.0f} s of self-play per iteration ({} games x {} plies)", iteration_seconds, config.self_play.games_per_iteration, TYPICAL_GAME_PLIES)

    if profile_path is not None:
        print_cprofile(profile_path)
        logger.info("saved {}; browse it with: uv run snakeviz {}", profile_path, profile_path)

    if not args.no_breakdown:
        breakdown(positions_of(game), network, evaluator, mcts, config.mcts.c_puct, ms_per_simulation)


if __name__ == "__main__":
    main()
