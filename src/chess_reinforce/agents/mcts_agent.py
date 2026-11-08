import chess

from chess_reinforce.algorithms.evaluator import Evaluator
from chess_reinforce.algorithms.mcts import MCTS
from chess_reinforce.algorithms.mcts_config import MCTSConfig


class MCTSAgent:
    def __init__(self, evaluator: Evaluator, config: MCTSConfig, seed: int | None = None) -> None:
        self._mcts = MCTS(evaluator, config, seed)

    def select_action(self, board: chess.Board) -> chess.Move:
        root = self._mcts.search(board, add_noise=False)
        return self._mcts.select_move(root, temperature=0)
