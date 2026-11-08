import time

import chess
import torch
from loguru import logger

from chess_reinforce.algorithms.evaluator import NetworkEvaluator
from chess_reinforce.algorithms.mcts import MCTS
from chess_reinforce.algorithms.mcts_config import MCTSConfig
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork

CANDIDATES = [
    ("alpha_zero 6x64", lambda: AlphaZeroNetwork(channels=64, num_layers=6)),
    ("alpha_zero 6x128", lambda: AlphaZeroNetwork(channels=128, num_layers=6)),
    ("alpha_zero 10x128", lambda: AlphaZeroNetwork(channels=128, num_layers=10)),
]

POSITIONS = [
    chess.Board(),
    chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8"),
]

NUM_SIMULATIONS = 300
REPEATS = 3
PLIES_PER_GAME = 150


def ms_per_simulation(mcts: MCTS) -> float:
    for board in POSITIONS:  # warm-up
        mcts.search(board, add_noise=True)

    start = time.perf_counter()
    for _ in range(REPEATS):
        for board in POSITIONS:
            mcts.search(board, add_noise=True)
    elapsed = time.perf_counter() - start
    return elapsed / (REPEATS * len(POSITIONS) * NUM_SIMULATIONS) * 1000


def ms_per_evaluation(evaluator: NetworkEvaluator) -> float:
    for board in POSITIONS:  # warm-up
        evaluator.evaluate(board)

    repeats = 200
    start = time.perf_counter()
    for _ in range(repeats):
        for board in POSITIONS:
            evaluator.evaluate(board)
    return (time.perf_counter() - start) / (repeats * len(POSITIONS)) * 1000


def main():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    config = MCTSConfig(num_simulations=NUM_SIMULATIONS)

    for name, network_class in CANDIDATES:
        for device in devices:
            network = network_class().to(device).eval()
            evaluator = NetworkEvaluator(network)
            mcts = MCTS(evaluator, config, seed=0)

            evaluation_ms = ms_per_evaluation(evaluator)
            simulation_ms = ms_per_simulation(mcts)
            game_seconds = simulation_ms * NUM_SIMULATIONS * PLIES_PER_GAME / 1000
            logger.info(
                "{:<18} | {:<4} | evaluate {:5.2f} ms | simulation {:5.2f} ms | network share {:3.0%} | ~{:5.0f} s per {}-ply game",
                name,
                device.type,
                evaluation_ms,
                simulation_ms,
                evaluation_ms / simulation_ms,
                game_seconds,
                PLIES_PER_GAME,
            )


if __name__ == "__main__":
    main()
