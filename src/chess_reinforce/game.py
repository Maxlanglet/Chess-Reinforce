from dataclasses import dataclass

import chess

from chess_reinforce.agents.base import Agent
from chess_reinforce.environment.chess_env import DEFAULT_MAX_PLIES, ChessEnvironment

UNFINISHED_RESULT = "*"


@dataclass(frozen=True)
class GameRecord:
    moves: tuple[chess.Move, ...]
    outcome: chess.Outcome | None
    truncated: bool
    start_fen: str | None = None

    @property
    def result(self) -> str:
        """PGN Result: "1-0", "0-1", "1/2-1/2", or "*" if truncated."""
        return UNFINISHED_RESULT if self.outcome is None else self.outcome.result()

    @property
    def num_plies(self) -> int:
        return len(self.moves)

    def initial_board(self) -> chess.Board:
        return chess.Board() if self.start_fen is None else chess.Board(self.start_fen)


def play_game(
    white: Agent,
    black: Agent,
    max_plies: int = DEFAULT_MAX_PLIES,
    start_fen: str | None = None,
) -> GameRecord:
    env = ChessEnvironment(max_plies=max_plies)
    board = env.reset(start_fen)
    agents = {chess.WHITE: white, chess.BLACK: black}
    moves: list[chess.Move] = []
    outcome: chess.Outcome | None = None

    while not env.is_over:
        step = env.step(agents[board.turn].select_action(board))
        board = step.observation
        moves.append(board.peek())
        outcome = step.info["outcome"]

    return GameRecord(
        moves=tuple(moves),
        outcome=outcome,
        truncated=env.is_truncated,
        start_fen=start_fen,
    )
