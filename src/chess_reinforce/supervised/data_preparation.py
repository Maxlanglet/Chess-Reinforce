"""Games to training positions: one Position per ply, from the side to move's point of view, and the game's split."""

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
    planes: np.ndarray  # (NUM_PLANES, 8, 8) float32, encode_board before the move
    legal_indices: np.ndarray  # (k,) int16, sorted
    played: int  # policy slot of the move played, one of legal_indices
    z: float  # game result from the side to move's view
    ply: int  # 0 for the first move of the game


def result_for(result: str, turn: chess.Color) -> float:
    match result:
        case "1-0":
            return 1.0 if turn == chess.WHITE else -1.0
        case "0-1":
            return 1.0 if turn == chess.BLACK else -1.0
        case "1/2-1/2":
            return 0.0
        case _:
            raise ValueError(f"Unexpected game result {result!r}")


def game_positions(game: chess.pgn.Game, skip_plies: int = 0) -> list[Position]:
    """One Position per ply, encoded while replaying the mainline (the repetition plane needs the move stack).
    The first skip_plies plies are replayed but not returned."""
    positions: list[Position] = []
    result = game.headers["Result"]
    board = game.board()
    for ply, move in enumerate(game.mainline_moves()):
        if ply >= skip_plies:
            positions.append(
                Position(
                    planes=encode_board(board),
                    legal_indices=np.flatnonzero(legal_mask(board)).astype(np.int16),
                    played=move_to_index(move, board.turn),
                    z=result_for(result, board.turn),
                    ply=ply,
                )
            )
        board.push(move)
    return positions


def split_of(site: str, seed: int, val_fraction: float, test_fraction: float) -> Split:
    """The game's split from a hash of its Site header and the seed: the same in every process, whatever the file order."""
    digest = hashlib.blake2b(f"{seed}:{site}".encode(), digest_size=8).digest()
    u = int.from_bytes(digest) / 2**64  # uniform in [0, 1)
    if u < val_fraction:
        return "val"
    if u < val_fraction + test_fraction:
        return "test"
    return "train"


def position_key(planes: np.ndarray) -> bytes:
    """Equal for two positions exactly when the network sees the same input (not the FEN: the half-move clock and repetition count)."""
    return hashlib.blake2b(planes.tobytes(), digest_size=16).digest()


def game_record(game: chess.pgn.Game, config: DataConfig, seed: int) -> tuple[Split, list[Position]]:
    """The game's split and positions. Runs in a worker process, so it depends on this game only."""
    split = split_of(game.headers["Site"], seed, config.val_fraction, config.test_fraction)
    return split, game_positions(game, config.skip_plies)


def iter_positions(path: Path, config: DataConfig, seed: int, workers: int, stats: FilterStats | None = None, limit: int | None = None) -> Iterator[tuple[Split, list[Position]]]:
    """(split, positions) for every game that passes the filters, in file order, parsed and encoded in worker processes."""
    fn = functools.partial(game_record, config=config, seed=seed)  # workers receive functions by name: no lambda
    yield from map_filtered_games(path, config, fn, workers, stats, limit=limit)
