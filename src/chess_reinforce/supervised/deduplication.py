"""Positions that occur in many games (the openings) merged into one record: move counts, mean result and a weight."""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import get_args

import numpy as np

from chess_reinforce.environment.encoding import HALFMOVE_PLANE, HALFMOVE_SCALE, NUM_PLANES
from chess_reinforce.supervised.config import DataConfig, DedupWeight
from chess_reinforce.supervised.data_preparation import Position, Split, iter_positions, position_key
from chess_reinforce.supervised.sources import FilterStats
from chess_reinforce.training.self_play_mcts import Sample

WEIGHTS: dict[DedupWeight, Callable[[int], float]] = {"one": lambda n: 1.0, "sqrt": math.sqrt, "count": float}

BINARY_PLANES = [plane for plane in range(NUM_PLANES) if plane != HALFMOVE_PLANE]  # every plane but the clock is 0 or 1


def pack_planes(planes: np.ndarray) -> tuple[bytes, int]:
    """The 0/1 planes as bits (152 bytes instead of 5,120 as float32) and the half-move clock as an integer."""
    bits = np.packbits(planes[BINARY_PLANES].astype(bool))
    return bits.tobytes(), round(float(planes[HALFMOVE_PLANE, 0, 0]) * HALFMOVE_SCALE)


def unpack_planes(bits: bytes, halfmove_clock: int) -> np.ndarray:
    """Exactly the float32 planes encode_board produced."""
    planes = np.empty((NUM_PLANES, 8, 8), dtype=np.float32)
    planes[BINARY_PLANES] = np.unpackbits(np.frombuffer(bits, dtype=np.uint8)).reshape(len(BINARY_PLANES), 8, 8)
    planes[HALFMOVE_PLANE] = halfmove_clock / HALFMOVE_SCALE
    return planes


@dataclass(frozen=True, slots=True)
class WeightedPosition:
    planes: np.ndarray  # (NUM_PLANES, 8, 8) float32
    legal_indices: np.ndarray  # (k,) int16, sorted
    move_counts: np.ndarray  # (k,) int32, aligned with legal_indices: how often each move was played here
    z: float  # mean result over those games, from the side to move's view
    weight: float  # 1 for a position seen once, weight(n) for one seen in n games

    def to_sample(self) -> Sample:
        return Sample(self.planes, self.legal_indices, (self.move_counts / self.move_counts.sum()).astype(np.float32), self.z)


@dataclass(slots=True)
class _Entry:
    """A position still collecting games. Mutable, unlike the records it becomes; planes packed, there can be millions."""

    bits: bytes
    halfmove_clock: int
    legal_indices: np.ndarray
    move_counts: np.ndarray
    z_sum: float = 0.0
    games: int = 0


class Deduplicator:
    """Merges identical positions from the first max_ply plies; later positions pass straight through with weight 1."""

    def __init__(self, max_ply: int, weight: Callable[[int], float]) -> None:
        self.max_ply = max_ply
        self.weight = weight
        self._entries: dict[bytes, _Entry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, position: Position) -> WeightedPosition | None:
        """The position itself if it is past max_ply; otherwise None, and it comes out of results() once merged."""
        if position.ply >= self.max_ply:
            counts = np.zeros(len(position.legal_indices), dtype=np.int32)
            counts[np.searchsorted(position.legal_indices, position.played)] = 1
            return WeightedPosition(position.planes, position.legal_indices, counts, position.z, 1.0)

        key = position_key(position.planes)
        entry = self._entries.get(key)
        if entry is None:
            entry = _Entry(*pack_planes(position.planes), position.legal_indices, np.zeros(len(position.legal_indices), dtype=np.int32))
            self._entries[key] = entry
        elif not np.array_equal(entry.legal_indices, position.legal_indices):
            raise ValueError("two positions with the same key have different legal moves")
        entry.move_counts[np.searchsorted(entry.legal_indices, position.played)] += 1
        entry.z_sum += position.z
        entry.games += 1
        return None

    def results(self) -> Iterator[WeightedPosition]:
        """The merged positions, in the order they were first seen; call it once every game has been added."""
        for entry in self._entries.values():
            planes = unpack_planes(entry.bits, entry.halfmove_clock)
            yield WeightedPosition(planes, entry.legal_indices, entry.move_counts, entry.z_sum / entry.games, self.weight(entry.games))


@dataclass
class SplitStats:
    games: int = 0
    positions: int = 0  # one per ply kept
    records: int = 0  # what the dataset holds: positions minus the duplicates merged away
    merged: int = 0  # records that came out of the Deduplicator (plies before dedup_plies)


@dataclass
class PositionStats:
    splits: dict[Split, SplitStats] = field(default_factory=lambda: {split: SplitStats() for split in get_args(Split)})

    def summary(self) -> str:
        games = sum(s.games for s in self.splits.values()) or 1
        lines = [f"{'split':<6}{'games':>10}{'share':>8}{'positions':>13}{'records':>13}{'merged':>11}{'removed':>9}"]
        for split, s in self.splits.items():
            removed = 1 - s.records / s.positions if s.positions else 0.0
            lines.append(f"{split:<6}{s.games:>10,}{s.games / games:>8.1%}{s.positions:>13,}{s.records:>13,}{s.merged:>11,}{removed:>9.1%}")
        return "\n".join(lines)


def iter_weighted_positions(
    path: Path,
    config: DataConfig,
    seed: int,
    stats: FilterStats | None = None,
    limit: int | None = None,
    position_stats: PositionStats | None = None,
) -> Iterator[tuple[Split, WeightedPosition]]:
    """Every training record of the file with its split: deep positions as they arrive, merged openings at the end.
    One Deduplicator per split, so a position is never merged across splits."""
    counts = (position_stats if position_stats is not None else PositionStats()).splits
    dedups = {split: Deduplicator(config.dedup_plies, WEIGHTS[config.dedup_weight]) for split in get_args(Split)}
    for split, positions in iter_positions(path, config, seed, config.workers, stats, limit):
        counts[split].games += 1
        counts[split].positions += len(positions)
        for position in positions:
            if (weighted := dedups[split].add(position)) is not None:
                counts[split].records += 1
                yield split, weighted
    for split, dedup in dedups.items():
        counts[split].records += len(dedup)
        counts[split].merged += len(dedup)
        yield from ((split, weighted) for weighted in dedup.results())
