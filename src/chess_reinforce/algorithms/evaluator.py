from typing import Protocol

import chess
import torch

from chess_reinforce.environment.encoding import NUM_ACTIONS, encode_board, move_to_index
from chess_reinforce.models.actor_critic import ActorCriticNetwork
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.models.policy_network import mask_logits

type ValueModel = ActorCriticNetwork | AlphaZeroNetwork


class EvaluatorError(Exception):
    pass


class TrainingEvaluatorError(EvaluatorError):
    pass


class GameOverEvaluatorError(EvaluatorError):
    pass


class Evaluator(Protocol):
    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]: ...


class UniformEvaluator:
    """No chess knowledge: equal priors and a value of 0. Isolates the search in tests and baselines."""

    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        moves = list(board.legal_moves)
        if not moves:
            raise GameOverEvaluatorError(f"Found no legal moves in {board.fen()}, the search must handle finished games.")
        return {move: 1 / len(moves) for move in moves}, 0.0


class NetworkEvaluator:
    def __init__(self, network: ValueModel) -> None:

        self._network = network
        self._device = next(network.parameters()).device

    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:

        if self._network.training:
            raise TrainingEvaluatorError("Network is in training mode, evaluator requires to be in evaluation mode.")

        moves = list(board.legal_moves)
        if not moves:
            raise GameOverEvaluatorError(f"Found no legal moves in {board.fen()}, the search must handle finished games.")

        indices = [move_to_index(move, board.turn) for move in moves]
        x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(self._device)
        mask = torch.zeros(1, NUM_ACTIONS, dtype=torch.bool, device=self._device)
        mask[0, indices] = True

        with torch.inference_mode():
            logits, value = self._network(x)
            probs = torch.softmax(mask_logits(logits, mask), dim=1)

        probs_cpu = probs[0].cpu().numpy()
        priors = {move: float(probs_cpu[i]) for move, i in zip(moves, indices, strict=True)}
        return priors, value.item()
