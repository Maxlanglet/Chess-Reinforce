from dataclasses import dataclass

import chess
import numpy as np

from chess_reinforce.algorithms.mcts import MCTS
from chess_reinforce.algorithms.reinforce import outcome_for_agent
from chess_reinforce.environment.chess_env import ChessEnvironment
from chess_reinforce.environment.encoding import encode_board
from chess_reinforce.game import GameRecord


@dataclass(frozen=True)
class Sample:
    planes: np.ndarray  # (NUM_PLANES, 8, 8), the position before the move
    pi: np.ndarray  # (NUM_ACTIONS,), root visit shares for that position
    z: float  # game result from the side to move's view; 0 for draws and truncated games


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
    env = ChessEnvironment(max_plies)
    board = env.reset(start_fen)
    outcome = board.outcome(claim_draw=True)

    pending: list[tuple[np.ndarray, np.ndarray, chess.Color]] = []
    moves: list[chess.Move] = []

    while not env.is_over:
        root = mcts.search(board, add_noise=True)
        pending.append((encode_board(board), mcts.policy_target(root, board), board.turn))

        temperature = 1.0 if len(moves) < sampling_plies else 0.0
        move = mcts.select_move(root, temperature)
        step = env.step(move)
        board = step.observation
        moves.append(move)
        outcome = step.info["outcome"]

    record = GameRecord(moves=tuple(moves), outcome=outcome, truncated=env.is_truncated, start_fen=start_fen)
    samples = [Sample(planes, pi, outcome_for_agent(record, turn)) for planes, pi, turn in pending]
    return SelfPlayGame(record=record, samples=samples)
