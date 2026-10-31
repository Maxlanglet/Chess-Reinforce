from typing import Protocol, runtime_checkable

import chess


@runtime_checkable
class Agent(Protocol):
    def select_action(self, board: chess.Board) -> chess.Move:
        """
        Agent returns a move. It can't play a move but it can look forward in the game.
        """  # noqa: E501
        pass
