"""Training records stored as fixed-size shards: one directory per shard, one .npy file per field, memory-mapped when read."""

import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chess_reinforce.supervised.deduplication import WeightedPosition, pack_planes, unpack_planes

PACKED_BYTES = 152  # 19 binary planes of 64 squares, 8 squares per byte
FIELDS = ("planes", "halfmove", "legal_offsets", "legal", "policy_offsets", "policy_moves", "policy_counts", "z", "weight")


@dataclass(frozen=True)
class ShardInfo:
    name: str
    records: int
    total_weight: float


def offsets_of(arrays: list[np.ndarray]) -> np.ndarray:
    """[0, len(a0), len(a0) + len(a1), ...]: array i of the concatenation is flat[offsets[i]:offsets[i + 1]]."""
    return np.concatenate([[0], np.cumsum([len(a) for a in arrays])]).astype(np.int64)


def check_shard(arrays: dict[str, np.ndarray]) -> None:
    """Raises if the fields are inconsistent; a wrong shard found at training time is much harder to trace back."""
    n = len(arrays["z"])
    for field in ("planes", "halfmove", "weight"):
        if len(arrays[field]) != n:
            raise ValueError(f"{field} has {len(arrays[field])} rows, z has {n}")
    for offsets_field, flat_fields in (("legal_offsets", ("legal",)), ("policy_offsets", ("policy_moves", "policy_counts"))):
        offsets = arrays[offsets_field]
        if len(offsets) != n + 1 or offsets[0] != 0 or np.any(np.diff(offsets) < 0):
            raise ValueError(f"{offsets_field} must hold {n + 1} non-decreasing offsets starting at 0")
        for flat in flat_fields:
            if offsets[-1] != len(arrays[flat]):
                raise ValueError(f"{offsets_field} ends at {offsets[-1]}, {flat} has {len(arrays[flat])} entries")
    if np.any(np.diff(arrays["policy_offsets"]) == 0):
        raise ValueError("every record needs at least one played move")
    if np.any(arrays["policy_counts"] == 0):
        raise ValueError("policy entries hold the moves played, so their counts are positive")


def load_shard(directory: Path, mmap: bool = True) -> dict[str, np.ndarray]:
    return {field: np.load(directory / f"{field}.npy", mmap_mode="r" if mmap else None) for field in FIELDS}


def read_record(shard: dict[str, np.ndarray], i: int) -> WeightedPosition:
    """Record i rebuilt field by field. Slow: the reference that batches are checked against."""
    legal = np.array(shard["legal"][shard["legal_offsets"][i] : shard["legal_offsets"][i + 1]])
    start, end = shard["policy_offsets"][i], shard["policy_offsets"][i + 1]
    moves, counts = shard["policy_moves"][start:end], shard["policy_counts"][start:end]
    slots = np.searchsorted(legal, moves)
    if np.any(slots >= len(legal)) or not np.array_equal(legal[np.minimum(slots, len(legal) - 1)], moves):
        raise ValueError(f"record {i} has a played move that is not among its legal moves")
    move_counts = np.zeros(len(legal), dtype=np.int32)
    move_counts[slots] = counts
    planes = unpack_planes(shard["planes"][i].tobytes(), int(shard["halfmove"][i]))
    return WeightedPosition(planes, legal, move_counts, float(shard["z"][i]), float(shard["weight"][i]))


class ShardWriter:
    """Writes one split's records into shards of shard_size records; the last shard may be partial."""

    def __init__(self, directory: Path, shard_size: int) -> None:
        if shard_size < 1:
            raise ValueError(f"shard_size must be positive, got {shard_size}")
        self.directory = directory
        self.shard_size = shard_size
        self.shards: list[ShardInfo] = []
        directory.mkdir(parents=True, exist_ok=True)
        self._reset()

    def _reset(self) -> None:
        self._count = 0
        self._planes = np.empty((self.shard_size, PACKED_BYTES), dtype=np.uint8)
        self._halfmove = np.empty(self.shard_size, dtype=np.uint8)
        self._z = np.empty(self.shard_size, dtype=np.float32)
        self._weight = np.empty(self.shard_size, dtype=np.float32)
        self._legal: list[np.ndarray] = []
        self._policy_moves: list[np.ndarray] = []
        self._policy_counts: list[np.ndarray] = []

    def add(self, record: WeightedPosition) -> None:
        bits, clock = pack_planes(record.planes)
        if not 0 <= clock <= np.iinfo(np.uint8).max:
            raise ValueError(f"half-move clock {clock} does not fit in uint8")
        row = self._count
        self._planes[row] = np.frombuffer(bits, dtype=np.uint8)
        self._halfmove[row] = clock
        self._z[row] = record.z
        self._weight[row] = record.weight

        played = np.flatnonzero(record.move_counts)  # only the moves played: one entry for most records
        self._legal.append(record.legal_indices.astype(np.int16))
        self._policy_moves.append(record.legal_indices[played].astype(np.int16))
        self._policy_counts.append(record.move_counts[played].astype(np.uint32))

        self._count += 1
        if self._count == self.shard_size:
            self._flush()

    def _flush(self) -> None:
        name = f"shard_{len(self.shards):04d}"
        final = self.directory / name
        if final.exists():
            raise FileExistsError(f"{final} already exists")

        n = self._count
        arrays = {
            "planes": self._planes[:n],
            "halfmove": self._halfmove[:n],
            "legal_offsets": offsets_of(self._legal),
            "legal": np.concatenate(self._legal),
            "policy_offsets": offsets_of(self._policy_moves),
            "policy_moves": np.concatenate(self._policy_moves),
            "policy_counts": np.concatenate(self._policy_counts),
            "z": self._z[:n],
            "weight": self._weight[:n],
        }
        check_shard(arrays)

        tmp = self.directory / f"{name}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)  # left by a crashed build
        tmp.mkdir()
        for field in FIELDS:
            np.save(tmp / f"{field}.npy", arrays[field])
        tmp.rename(final)  # a shard directory without .tmp is always complete

        self.shards.append(ShardInfo(name, n, float(arrays["weight"].sum(dtype=np.float64))))
        self._reset()

    def close(self) -> list[ShardInfo]:
        if self._count > 0:
            self._flush()
        return self.shards
