from collections.abc import Generator
from typing import Any, Protocol, runtime_checkable

import chess


@runtime_checkable
class Agent(Protocol):
    def select_action(self, board: chess.Board) -> chess.Move:
        """
        Agent returns a move. It can't play a move but it can look forward in the game.
        """  # noqa: E501
        pass


@runtime_checkable
class SteppedAgent(Protocol):
    """An agent that can pause for the network: yields (evaluator, board) requests, returns the move."""

    def select_action_steps(self, board: chess.Board) -> Generator[Any, Any, chess.Move]: ...
