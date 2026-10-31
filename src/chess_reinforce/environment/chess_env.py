from dataclasses import dataclass, field
from typing import Any

import chess

from chess_reinforce.config import get_settings


@dataclass(frozen=True)
class StepResult:
    observation: chess.Board
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


class ChessEnvironmentError(Exception):
    """Chess environment error"""

    pass


class IllegalMoveError(ChessEnvironmentError):
    """Illegal Move played"""

    pass


class GameOverError(ChessEnvironmentError):
    """Game is over"""

    pass


class ChessEnvironment:
    def __init__(self, max_plies: int = get_settings().max_plies) -> None:
        if max_plies < 1:
            raise ValueError(f"max plies must be >= 1, got {max_plies}")
        self._board = chess.Board()
        self._max_plies = max_plies
        self.reset()

    def reset(self, fen: str | None = None) -> None:
        """Start a new game"""
        self._board = chess.Board() if fen is None else chess.Board(fen)
        self._outcome = self._board.outcome(claim_draw=True)
        return self.get_observation()

    def get_observation(self) -> str:
        """Return the current board representation, including his move history"""
        return self._board.copy()

    def get_legal_actions(self) -> list[chess.Move]:
        """Return all legal moves"""
        return list(self._board.legal_moves)

    @property
    def is_terminated(self) -> bool:
        return self._outcome is not None

    @property
    def is_truncated(self) -> bool:
        plies_played = len(self._board.move_stack)
        return not self.is_terminated and plies_played >= self._max_plies

    @property
    def is_over(self) -> bool:
        return self.is_terminated or self.is_truncated

    def step(self, action: chess.Move) -> StepResult:
        """Apply ``action`` and return the resulting transition.
        Raises:
            GameOverError: If the game is already over.
            IllegalMoveError: If ``action`` is not legal. The state is unchanged.
        """
        if self.is_over:
            raise GameOverError("Cannot play a move: the game is over. Call reset().")

        if not self._board.is_legal(action):
            raise IllegalMoveError(
                f"Illegal move {action.uci()} in position {self._board.fen()}"
            )

        mover = self._board.turn
        self._board.push(action)
        self._outcome = self._board.outcome(claim_draw=True)

        return StepResult(
            observation=self.get_observation(),
            reward=self._reward_for(mover),
            terminated=self.is_terminated,
            truncated=self.is_truncated,
            info={"outcome": self._outcome},
        )

    def _reward_for(self, color: chess.Color) -> float:
        if self._outcome is None or self._outcome.winner is None:
            return 0.0

        return 1.0 if self._outcome.winner == color else -1.0
