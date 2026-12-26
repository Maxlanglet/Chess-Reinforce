from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from chess_reinforce.environment.encoding import NUM_ACTIONS, NUM_PLANES
from chess_reinforce.training.self_play_mcts import Sample


@dataclass(frozen=True)
class Batch:
    planes: np.ndarray  # (B, NUM_PLANES, 8, 8) float32
    pi: np.ndarray  # (B, NUM_ACTIONS) float32, MCTS visit shares
    mask: np.ndarray  # (B, NUM_ACTIONS) bool, legal moves
    z: np.ndarray  # (B,) float32, game result from the side to move's view

    def __len__(self) -> int:
        return len(self.z)


class BatchSource(Protocol):
    """What Learner.train_step needs: the self-play ReplayBuffer and the supervised PositionDataset."""

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> Batch: ...


class MixedBatchSource:
    """Draws each row of a batch from one of two sources: the dataset with probability `fraction`, the buffer otherwise.

    The fine-tuning anchor against forgetting: every batch carries a few supervised positions next
    to the self-play samples. Rows are assigned per row, not per batch, so the mix is exact in
    expectation and the batch size stays the same.
    """

    def __init__(self, primary: BatchSource, secondary: BatchSource, fraction: float) -> None:
        if not 0.0 < fraction < 1.0:
            raise ValueError(f"fraction must be in (0, 1), got {fraction}")
        self._primary = primary
        self._secondary = secondary
        self._fraction = fraction

    @property
    def fraction(self) -> float:
        return self._fraction

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> Batch:
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        # ReplayBuffer draws without replacement, so a source cannot give more rows than it holds.
        # Each side takes its share, capped at what it can give; whatever is left over goes to the
        # other side, so the batch always has exactly batch_size rows and the mix stays exact as
        # long as the two sources together cover the batch.
        primary = min(int((rng.random(batch_size) >= self._fraction).sum()), len(self._primary))
        secondary = min(batch_size - primary, len(self._secondary))
        primary = batch_size - secondary  # the leftover goes to the primary, which is the buffer

        parts = [source.sample_batch(rows, rng) for source, rows in ((self._primary, primary), (self._secondary, secondary)) if rows > 0]
        if len(parts) == 1:
            return parts[0]  # a small batch can land entirely on one side
        return Batch(
            planes=np.concatenate([part.planes for part in parts]),
            pi=np.concatenate([part.pi for part in parts]),
            mask=np.concatenate([part.mask for part in parts]),
            z=np.concatenate([part.z for part in parts]),
        )


class ReplayBuffer:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")

        self._capacity = capacity
        self._items: list[Sample] = []
        self._next: int = 0
        self.total_added = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    def __len__(self) -> int:
        return len(self._items)

    def add(self, sample: Sample) -> None:
        if len(self._items) < self._capacity:
            self._items.append(sample)
        else:
            self._items[self._next] = sample

        self._next = (self._next + 1) % self._capacity
        self.total_added += 1

    def extend(self, samples: Iterable[Sample]) -> None:
        for sample in samples:
            self.add(sample)

    def sample_batch(self, batch_size: int, rng: np.random.Generator) -> Batch:
        if not 0 < batch_size <= len(self):
            raise ValueError(f"batch_size must be in [1, {len(self)}], got {batch_size}")

        rows = rng.choice(len(self), size=batch_size, replace=False)
        planes = np.empty((batch_size, NUM_PLANES, 8, 8), dtype=np.float32)
        pi = np.zeros((batch_size, NUM_ACTIONS), dtype=np.float32)
        mask = np.zeros((batch_size, NUM_ACTIONS), dtype=bool)
        z = np.empty(batch_size, dtype=np.float32)

        for row, i in enumerate(rows):
            sample = self._items[i]
            planes[row] = sample.planes
            pi[row, sample.legal_indices] = sample.legal_pi
            mask[row, sample.legal_indices] = True
            z[row] = sample.z

        return Batch(planes, pi, mask, z)
