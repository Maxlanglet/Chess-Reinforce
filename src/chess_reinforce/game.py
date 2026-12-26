from collections.abc import Generator
from dataclasses import dataclass

import chess
import chess.pgn

from chess_reinforce.agents.base import Agent, SteppedAgent
from chess_reinforce.algorithms.evaluator import Evaluation
from chess_reinforce.algorithms.mcts import Request, run_batched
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

    @property
    def termination(self) -> str:
        return self.outcome.termination.name.lower() if self.outcome else "max_plies"

    def initial_board(self) -> chess.Board:
        return chess.Board() if self.start_fen is None else chess.Board(self.start_fen)


def record_to_pgn(record: GameRecord, white: str = "?", black: str = "?", opening: tuple[chess.Move, ...] = ()) -> chess.pgn.Game:
    """``opening``: random moves played before ``record.start_fen``, kept in the PGN so it starts from the initial position."""
    pgn = chess.pgn.Game()
    if not opening:
        pgn.setup(record.initial_board())  # adds FEN/SetUp headers only for a non-standard start
    pgn.headers.update(White=white, Black=black, Result=record.result)
    node: chess.pgn.GameNode = pgn
    for move in opening:
        node = node.add_variation(move)
    if opening:
        node.comment = "end of random opening"
    for move in record.moves:
        node = node.add_variation(move)
    return pgn


def play_game(
    white: Agent,
    black: Agent,
    max_plies: int = DEFAULT_MAX_PLIES,
    start_fen: str | None = None,
) -> GameRecord:
    return run_batched([play_game_steps(white, black, max_plies, start_fen)])[0]


def play_game_steps(
    white: Agent,
    black: Agent,
    max_plies: int = DEFAULT_MAX_PLIES,
    start_fen: str | None = None,
) -> Generator[Request, Evaluation, GameRecord]:
    """play_game as a generator: a SteppedAgent's network requests are yielded, so many games can share batches."""
    env = ChessEnvironment(max_plies=max_plies)
    board = env.reset(start_fen)
    agents = {chess.WHITE: white, chess.BLACK: black}
    moves: list[chess.Move] = []
    outcome: chess.Outcome | None = None

    while not env.is_over:
        agent = agents[board.turn]
        if isinstance(agent, SteppedAgent):
            move = yield from agent.select_action_steps(board)
        else:
            move = agent.select_action(board)
        step = env.step(move)
        board = step.observation
        moves.append(board.peek())
        outcome = step.info["outcome"]

    return GameRecord(
        moves=tuple(moves),
        outcome=outcome,
        truncated=env.is_truncated,
        start_fen=start_fen,
    )
