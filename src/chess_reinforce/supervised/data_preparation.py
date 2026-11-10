from dataclasses import dataclass
from typing import Literal

import chess
import chess.pgn
import numpy as np

from chess_reinforce.environment.encoding import encode_board, legal_mask, move_to_index

Split = Literal["train", "val", "test"]


@dataclass(frozen=True, slots=True)
class Position:
    planes: np.ndarray
    legal_indices: np.ndarray
    played: int
    z: float
    ply: int


"""[Event "Rated Blitz game"]
[Site "https://lichess.org/sample03"]
[Result "1-0"]
[WhiteElo "2300"]
[BlackElo "2250"]
[TimeControl "300+0"]
[Termination "Normal"]

1. e4 e5 2. Ke3 Nc6 1-0"""


def result_for(result: str, turn: chess.Color) -> float:
    if result == "1-0":
        return 1.0 if turn == chess.WHITE else -1.0
    elif result == "0-1":
        return 1.0 if turn == chess.BLACK else -1.0
    else:
        return 0.0


def game_positions(game: chess.pgn.Game, skip_plies: int = 0) -> list[Position]:

    positions: list[Position] = []

    board = chess.Board()
    for i, move in enumerate(game.mainline_moves()):
        if i < skip_plies:
            continue
        played = move_to_index(move, board.turn)
        planes = encode_board(board)
        legal_index = legal_mask(board)

        board.push(move)

        positions.append(
            Position(
                planes=planes,
                legal_indices=legal_index,
                played=played,
                z=result_for(game.headers.get("Result")),
                ply=i,
            )
        )

    return positions
