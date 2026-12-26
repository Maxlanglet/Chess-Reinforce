import random
from dataclasses import dataclass, field

import chess

from chess_reinforce.agents.base import Agent
from chess_reinforce.algorithms.mcts import run_batched
from chess_reinforce.game import GameRecord, play_game_steps


@dataclass(frozen=True)
class PlayedGame:
    white: str
    black: str
    record: GameRecord
    opening: tuple[chess.Move, ...] = ()  # random moves played before record.start_fen


@dataclass
class MatchResult:
    agent: str
    opponent: str
    wins: int = 0
    draws: int = 0
    losses: int = 0
    unfinished: int = 0
    terminations: dict[str, int] = field(default_factory=dict)  # a Counter would be mangled by dataclasses.asdict

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses + self.unfinished

    @property
    def score(self) -> float:
        if self.games == 0:
            return 0.0

        return (self.wins + 0.5 * (self.draws + self.unfinished)) / self.games

    def add(self, record: GameRecord, agent_is_white: bool) -> None:
        self.terminations[record.termination] = self.terminations.get(record.termination, 0) + 1
        match record.result:
            case "1/2-1/2":
                self.draws += 1
            case "*":
                self.unfinished += 1

            case "1-0" | "0-1":
                agent_won = (record.result == "1-0") == agent_is_white
                if agent_won:
                    self.wins += 1
                else:
                    self.losses += 1
            case other:
                raise ValueError(f"Unknown Result {other}")


def agent_name(agent: Agent) -> str:
    return type(agent).__name__


def random_openings(rng: random.Random, plies: int) -> tuple[chess.Move, ...]:
    """Up to `plies` random moves from the initial position; retried until the position is not already decided."""
    while True:
        board = chess.Board()
        for _ in range(plies):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over(claim_draw=True):
            return tuple(board.move_stack)


def board_after(moves: tuple[chess.Move, ...]) -> chess.Board:
    board = chess.Board()
    for move in moves:
        board.push(move)
    return board


def play_match(
    agent: Agent,
    opponent: Agent,
    num_pairs: int,
    max_plies: int,
    agent_label: str | None = None,
    opponent_label: str | None = None,
    seed: int = 0,
    opening_plies: int = 0,
) -> tuple[MatchResult, list[PlayedGame]]:
    """All games are played side by side, so the network requests of MCTS agents are batched across games."""
    agent_label = agent_label or agent_name(agent)
    opponent_label = opponent_label or agent_name(opponent)
    rng = random.Random(seed)
    setups: list[tuple[bool, tuple[chess.Move, ...]]] = []  # (agent_is_white, opening) per game
    for _ in range(num_pairs):
        opening = random_openings(rng, opening_plies) if opening_plies else ()
        setups += [(True, opening), (False, opening)]

    steps = []
    for agent_is_white, opening in setups:
        white, black = (agent, opponent) if agent_is_white else (opponent, agent)
        steps.append(play_game_steps(white, black, max_plies=max_plies, start_fen=board_after(opening).fen() if opening else None))
    records = run_batched(steps)

    result = MatchResult(agent=agent_label, opponent=opponent_label)
    games: list[PlayedGame] = []
    for (agent_is_white, opening), record in zip(setups, records, strict=True):
        white_label, black_label = (agent_label, opponent_label) if agent_is_white else (opponent_label, agent_label)
        result.add(record, agent_is_white)
        games.append(PlayedGame(white_label, black_label, record, opening))
    return result, games
