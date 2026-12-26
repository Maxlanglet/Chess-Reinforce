from collections.abc import Generator

import chess

from chess_reinforce.algorithms.evaluator import Evaluation, Evaluator
from chess_reinforce.algorithms.mcts import MCTS, Request, tagged
from chess_reinforce.algorithms.mcts_config import MCTSConfig


class MCTSAgent:
    def __init__(self, evaluator: Evaluator, config: MCTSConfig, seed: int | None = None) -> None:
        self._mcts = MCTS(evaluator, config, seed)

    def select_action(self, board: chess.Board) -> chess.Move:
        root = self._mcts.search(board, add_noise=False)
        return self._mcts.select_move(root, temperature=0)

    def select_action_steps(self, board: chess.Board) -> Generator[Request, Evaluation, chess.Move]:
        root = yield from tagged(self._mcts.search_steps(board, add_noise=False), self._mcts.evaluator)
        return self._mcts.select_move(root, temperature=0)
