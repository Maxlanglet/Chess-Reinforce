import functools
import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import chess
import chess.pgn
import numpy as np

from chess_reinforce.environment.encoding import encode_board, legal_mask, move_to_index
from chess_reinforce.supervised.config import DataConfig
from chess_reinforce.supervised.parallel import map_filtered_games
from chess_reinforce.supervised.sources import FilterStats

Split = Literal["train", "val", "test"]


@dataclass(frozen=True, slots=True)
class Position:
    planes: np.ndarray
    legal_indices: np.ndarray
    played: int
    z: float
    ply: int


def result_for(result: str, turn: chess.Color) -> float:
    match result:
        case "1-0":
            return 1.0 if turn == chess.WHITE else -1.0
        case "0-1":
            return 1.0 if turn == chess.BLACK else -1.0
        case "1/2-1/2":
            return 0.0
        case _:
            raise ValueError("Unexpected game result.")


def game_positions(game: chess.pgn.Game, skip_plies: int = 0) -> list[Position]:

    positions: list[Position] = []

    board = game.board()
    for i, move in enumerate(game.mainline_moves()):
        if i < skip_plies:
            board.push(move)
            continue
        turn = board.turn
        played = move_to_index(move, turn)
        planes = encode_board(board)
        legal_index = np.flatnonzero(legal_mask(board)).astype(np.int16)

        board.push(move)

        positions.append(
            Position(
                planes=planes,
                legal_indices=legal_index,
                played=played,
                z=result_for(game.headers["Result"], turn),
                ply=i,
            )
        )

    return positions


def split_of(site: str, seed: int, val_fraction: float, test_fraction: float) -> Split:

    site = f"{seed}:{site}"
    bytes = hashlib.blake2b(site.encode("utf-8"), digest_size=8).digest()
    hash_prob = int.from_bytes(bytes) / 2**64

    if hash_prob <= val_fraction:
        return "val"

    elif val_fraction < hash_prob <= test_fraction + val_fraction:
        return "test"
    else:
        return "train"


def game_record(game: chess.pgn.Game, config: DataConfig, seed: int) -> tuple[Split, list[Position]]:

    site = game.headers["Site"]
    split = split_of(site, seed, config.val_fraction, config.test_fraction)

    positions = game_positions(game, config.skip_plies)

    return (split, positions)


def iter_positions(path: Path, config: DataConfig, seed: int, workers: int, stats: FilterStats | None = None, limit: int | None = None) -> Iterator[tuple[Split, list[Position]]]:

    fn = functools.partial(game_record, config=config, seed=seed)
    yield from map_filtered_games(path, config, fn, workers, stats, limit=limit)
