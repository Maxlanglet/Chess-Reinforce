"""One split of a dataset built by scripts/build_dataset.py: memory-mapped shards, records drawn in proportion to their weight."""

import json
import os
from pathlib import Path

import numpy as np

from chess_reinforce.environment.encoding import HALFMOVE_PLANE, HALFMOVE_SCALE, NUM_ACTIONS, NUM_PLANES
from chess_reinforce.supervised.data_preparation import Split
from chess_reinforce.supervised.deduplication import BINARY_PLANES
from chess_reinforce.supervised.shard_writer import PACKED_BYTES, load_shard
from chess_reinforce.training.replay_buffer import Batch

FORMAT_VERSION = 1


def gather_ragged(offsets: np.ndarray, flat: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The slices flat[offsets[r]:offsets[r + 1]] of every row r, joined: (position of the row in `rows`, value) for each entry."""
    starts = offsets[rows]
    lengths = offsets[rows + 1] - starts
    row_ids = np.repeat(np.arange(len(rows)), lengths)
    first_entry_of_row = np.cumsum(lengths) - lengths
    within = np.arange(lengths.sum()) - np.repeat(first_entry_of_row, lengths)  # 0, 1, 2, ... restarting at every row
    return row_ids, flat[np.repeat(starts, lengths) + within]


class PositionDataset:
    def __init__(self, directory: Path, split: Split, smoothing: float = 0.0, preload: bool = True) -> None:
        if not 0.0 <= smoothing < 1.0:
            raise ValueError(f"smoothing must be in [0, 1), got {smoothing}")
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"{manifest_path} not found: not a dataset, or its build did not finish")
        manifest = json.loads(manifest_path.read_text())

        if manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"format_version {manifest.get('format_version')}, expected {FORMAT_VERSION}: rebuild the dataset")
        if manifest.get("num_planes") != NUM_PLANES:
            raise ValueError(f"num_planes {manifest.get('num_planes')}, expected {NUM_PLANES}: rebuild the dataset")
        if split not in manifest["splits"]:
            raise ValueError(f"split {split!r} not in {list(manifest['splits'])}")

        shards_info = manifest["splits"][split]["shards"]
        if not shards_info:
            raise ValueError(f"split {split!r} has no records")
        self._shards = [load_shard(directory / split / info["name"]) for info in shards_info]
        if preload:
            # Random reads from disk cost ~0.5 s per batch, from the page cache ~5 ms: read every file ahead, in order, in the background
            for info in shards_info:
                for path in (directory / split / info["name"]).glob("*.npy"):
                    with open(path, "rb") as f:
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_WILLNEED)

        sizes = [info["records"] for info in shards_info]
        self._shards_start = np.concatenate([[0], np.cumsum(sizes)])  # shard i holds the global records [start[i], start[i + 1])

        all_weights = np.concatenate([shard["weight"] for shard in self._shards])
        self._cumulative_weights = np.cumsum(all_weights, dtype=np.float64)  # float32 stops counting by 1 above 2**24

        self.manifest = manifest
        self.smoothing = smoothing
        self._split = split
        self._directory = directory

    def __len__(self) -> int:
        return int(self._shards_start[-1])

    def sample_indices(self, batch_size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """(shard number, row in that shard) for batch_size records drawn with replacement, in proportion to their weight."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        darts = rng.random(batch_size) * self._cumulative_weights[-1]
        records = np.searchsorted(self._cumulative_weights, darts, side="right")
        records = np.minimum(records, len(self) - 1)  # rounding can land a dart exactly on the total
        shards = np.searchsorted(self._shards_start, records, side="right") - 1
        rows = records - self._shards_start[shards]
        return shards, rows

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> Batch:
        """The same interface as ReplayBuffer.sample_batch, so Learner.train_step takes either."""
        return self.batch(*self.sample_indices(batch_size, rng))

    def batch(self, shards: np.ndarray, rows: np.ndarray) -> Batch:
        """Batch row i is record rows[i] of shard shards[i]."""
        n = len(rows)
        bits = np.empty((n, PACKED_BYTES), dtype=np.uint8)
        halfmove = np.empty(n, dtype=np.uint8)
        z = np.empty(n, dtype=np.float32)
        pi = np.zeros((n, NUM_ACTIONS), dtype=np.float32)
        mask = np.zeros((n, NUM_ACTIONS), dtype=bool)

        for s in np.unique(shards):
            in_shard = np.flatnonzero(shards == s)  # batch rows that come from this shard
            shard, r = self._shards[s], rows[in_shard]
            bits[in_shard] = shard["planes"][r]
            halfmove[in_shard] = shard["halfmove"][r]
            z[in_shard] = shard["z"][r]

            legal_rows, legal = gather_ragged(shard["legal_offsets"], shard["legal"], r)
            mask[in_shard[legal_rows], legal] = True

            played_rows, moves = gather_ragged(shard["policy_offsets"], shard["policy_moves"], r)
            _, counts = gather_ragged(shard["policy_offsets"], shard["policy_counts"], r)
            totals = np.bincount(played_rows, weights=counts, minlength=len(r))
            pi[in_shard[played_rows], moves] = (1.0 - self.smoothing) * counts / totals[played_rows]
            if self.smoothing > 0:
                legal_per_row = np.bincount(legal_rows, minlength=len(r))
                pi[in_shard[legal_rows], legal] += self.smoothing / legal_per_row[legal_rows]

        planes = np.empty((n, NUM_PLANES, 8, 8), dtype=np.float32)
        planes[:, BINARY_PLANES] = np.unpackbits(bits, axis=1).reshape(n, len(BINARY_PLANES), 8, 8)
        planes[:, HALFMOVE_PLANE] = (halfmove / HALFMOVE_SCALE)[:, None, None]
        return Batch(planes, pi, mask, z)
