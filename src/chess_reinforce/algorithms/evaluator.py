from typing import Protocol

import chess
import numpy as np
import torch

from chess_reinforce.environment.encoding import NUM_ACTIONS, encode_board, move_to_index
from chess_reinforce.models.actor_critic import ActorCriticNetwork
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.models.policy_network import mask_logits

type ValueModel = ActorCriticNetwork | AlphaZeroNetwork
type Evaluation = tuple[dict[chess.Move, float], float]  # priors over the legal moves, value for the side to move


class EvaluatorError(Exception):
    pass


class TrainingEvaluatorError(EvaluatorError):
    pass


class GameOverEvaluatorError(EvaluatorError):
    pass


class Evaluator(Protocol):
    def evaluate(self, board: chess.Board) -> Evaluation: ...
    def evaluate_batch(self, boards: list[chess.Board]) -> list[Evaluation]: ...


class UniformEvaluator:
    """No chess knowledge: equal priors and a value of 0. Isolates the search in tests and baselines."""

    def evaluate(self, board: chess.Board) -> Evaluation:
        moves = list(board.legal_moves)
        if not moves:
            raise GameOverEvaluatorError(f"Found no legal moves in {board.fen()}, the search must handle finished games.")
        return {move: 1 / len(moves) for move in moves}, 0.0

    def evaluate_batch(self, boards: list[chess.Board]) -> list[Evaluation]:
        return [self.evaluate(board) for board in boards]


class NetworkEvaluator:
    def __init__(self, network: ValueModel) -> None:
        self._network = network
        self._device = next(network.parameters()).device
        self.calls = 0  # network calls so far; boards / calls is the mean batch size
        self.boards = 0

    def evaluate(self, board: chess.Board) -> Evaluation:
        return self.evaluate_batch([board])[0]

    def evaluate_batch(self, boards: list[chess.Board]) -> list[Evaluation]:
        """One forward pass for all boards. Batch norm in eval() mode keeps the boards independent of each other."""
        if self._network.training:
            raise TrainingEvaluatorError("Network is in training mode, evaluator requires to be in evaluation mode.")

        moves = [list(board.legal_moves) for board in boards]
        for board, legal in zip(boards, moves, strict=True):
            if not legal:
                raise GameOverEvaluatorError(f"Found no legal moves in {board.fen()}, the search must handle finished games.")

        indices = [[move_to_index(move, board.turn) for move in legal] for board, legal in zip(boards, moves, strict=True)]
        planes = np.stack([encode_board(board) for board in boards])
        mask = np.zeros((len(boards), NUM_ACTIONS), dtype=bool)
        for row, legal_indices in enumerate(indices):
            mask[row, legal_indices] = True

        with torch.inference_mode():
            logits, values = self._network(torch.from_numpy(planes).to(self._device))
            probs = torch.softmax(mask_logits(logits, torch.from_numpy(mask).to(self._device)), dim=1)

        probs, values = probs.cpu().numpy(), values.cpu().numpy()  # one wait for the GPU, for the whole batch
        self.calls += 1
        self.boards += len(boards)

        return [({move: float(p) for move, p in zip(legal, probs[row, legal_indices], strict=True)}, float(values[row])) for row, (legal, legal_indices) in enumerate(zip(moves, indices, strict=True))]
