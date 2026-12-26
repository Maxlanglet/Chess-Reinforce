from collections.abc import Generator
from dataclasses import dataclass

import chess
import numpy as np

from chess_reinforce.algorithms.evaluator import Evaluation, Evaluator
from chess_reinforce.algorithms.mcts import MCTS, run_batched, run_with, tagged
from chess_reinforce.algorithms.reinforce import outcome_for_agent
from chess_reinforce.environment.chess_env import ChessEnvironment
from chess_reinforce.environment.encoding import dense_policy, encode_board
from chess_reinforce.game import GameRecord


@dataclass(frozen=True)
class Sample:
    planes: np.ndarray  # (NUM_PLANES, 8, 8), the position before the move
    legal_indices: np.ndarray  # (k,) int16, policy slot of every legal move
    legal_pi: np.ndarray  # (NUM_ACTIONS,), root visit shares for that position
    z: float  # game result from the side to move's view; 0 for draws and truncated games

    def __post_init__(self) -> None:
        if self.legal_indices.ndim != 1 or self.legal_indices.shape != self.legal_pi.shape:
            raise ValueError(f"legal_indices {self.legal_indices.shape} and legal_pi {self.legal_pi.shape} must be matching 1-D arrays")
        if len(np.unique(self.legal_indices)) != len(self.legal_indices):
            raise ValueError("legal_indices contains duplicate policy slots")
        if not np.isclose(self.legal_pi.sum(), 1.0, atol=1e-4):
            raise ValueError(f"legal_pi must sum to 1, got {self.legal_pi.sum()}")
        if not -1.0 <= self.z <= 1.0:
            raise ValueError(f"z must be in [-1, 1], got {self.z}")

    @property
    def pi(self) -> np.ndarray:
        return dense_policy(self.legal_indices, self.legal_pi)


@dataclass(frozen=True)
class SelfPlayGame:
    record: GameRecord
    samples: list[Sample]


def play_self_play_game(
    mcts: MCTS,
    max_plies: int,
    sampling_plies: int = 30,
    start_fen: str | None = None,
) -> SelfPlayGame:
    return run_with(self_play_steps(mcts, max_plies, sampling_plies, start_fen), mcts.evaluator)


def play_self_play_games(searches: list[MCTS], evaluator: Evaluator, max_plies: int, sampling_plies: int = 30) -> list[SelfPlayGame]:
    """One game per MCTS, all played side by side with batched network calls."""
    return run_batched([tagged(self_play_steps(mcts, max_plies, sampling_plies), evaluator) for mcts in searches])


def self_play_steps(
    mcts: MCTS,
    max_plies: int,
    sampling_plies: int = 30,
    start_fen: str | None = None,
) -> Generator[chess.Board, Evaluation, SelfPlayGame]:
    env = ChessEnvironment(max_plies)
    board = env.reset(start_fen)
    outcome = board.outcome(claim_draw=True)

    pending: list[tuple[np.ndarray, np.ndarray, np.ndarray, chess.Color]] = []
    moves: list[chess.Move] = []

    while not env.is_over:
        root = yield from mcts.search_steps(board, add_noise=True)
        indices, shares = mcts.policy_target(root, board)
        pending.append((encode_board(board), indices, shares, board.turn))

        temperature = 1.0 if len(moves) < sampling_plies else 0.0
        move = mcts.select_move(root, temperature)
        step = env.step(move)
        board = step.observation
        moves.append(move)
        outcome = step.info["outcome"]

    record = GameRecord(moves=tuple(moves), outcome=outcome, truncated=env.is_truncated, start_fen=start_fen)
    samples = [Sample(planes, indices, shares, outcome_for_agent(record, turn)) for planes, indices, shares, turn in pending]
    return SelfPlayGame(record=record, samples=samples)
