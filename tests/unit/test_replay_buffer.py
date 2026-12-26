import numpy as np
import pytest

from chess_reinforce.algorithms.evaluator import UniformEvaluator
from chess_reinforce.algorithms.mcts import MCTS
from chess_reinforce.algorithms.mcts_config import MCTSConfig
from chess_reinforce.environment.encoding import NUM_ACTIONS, NUM_PLANES, legal_mask
from chess_reinforce.training.replay_buffer import MixedBatchSource, ReplayBuffer
from chess_reinforce.training.self_play_mcts import Sample, play_self_play_game

INDICES = np.array([0, 1], dtype=np.int16)
SHARES = np.array([0.25, 0.75], dtype=np.float32)


def make_sample(tag: float) -> Sample:
    """Synthetic sample whose planes are all equal to ``tag``, to tell samples apart."""
    return Sample(np.full((NUM_PLANES, 8, 8), tag, dtype=np.float32), INDICES, SHARES, z=0.0)


def stored_tags(buffer: ReplayBuffer) -> set[float]:
    batch = buffer.sample_batch(len(buffer), np.random.default_rng(0))  # without replacement: every sample once
    return {float(planes[0, 0, 0]) for planes in batch.planes}


def filled(capacity: int, count: int) -> ReplayBuffer:
    buffer = ReplayBuffer(capacity)
    buffer.extend(make_sample(tag) for tag in range(1, count + 1))
    return buffer


# Capacity and eviction


@pytest.mark.parametrize("capacity", [0, -1])
def test_rejects_non_positive_capacity(capacity: int) -> None:
    with pytest.raises(ValueError):
        ReplayBuffer(capacity)


def test_length_stops_at_capacity() -> None:
    buffer = filled(capacity=5, count=8)

    assert len(buffer) == 5
    assert buffer.total_added == 8


def test_oldest_samples_are_evicted_first() -> None:
    assert stored_tags(filled(capacity=5, count=7)) == {3, 4, 5, 6, 7}


def test_eviction_keeps_working_after_several_wraps() -> None:
    assert stored_tags(filled(capacity=5, count=23)) == {19, 20, 21, 22, 23}


# Batches


def test_batch_shapes_and_dtypes() -> None:
    batch = filled(capacity=10, count=10).sample_batch(4, np.random.default_rng(0))

    assert len(batch) == 4
    assert batch.planes.shape == (4, NUM_PLANES, 8, 8) and batch.planes.dtype == np.float32
    assert batch.pi.shape == (4, NUM_ACTIONS) and batch.pi.dtype == np.float32
    assert batch.mask.shape == (4, NUM_ACTIONS) and batch.mask.dtype == np.bool_
    assert batch.z.shape == (4,) and batch.z.dtype == np.float32


@pytest.mark.parametrize("batch_size", [0, 4])
def test_batch_size_must_fit_the_buffer(batch_size: int) -> None:
    with pytest.raises(ValueError):
        filled(capacity=5, count=3).sample_batch(batch_size, np.random.default_rng(0))


def test_same_seed_gives_the_same_batch() -> None:
    buffer = filled(capacity=50, count=50)
    first = buffer.sample_batch(8, np.random.default_rng(7))
    second = buffer.sample_batch(8, np.random.default_rng(7))

    assert (first.planes == second.planes).all()


def test_batch_is_a_copy_of_the_stored_samples() -> None:
    buffer = filled(capacity=3, count=3)
    batch = buffer.sample_batch(3, np.random.default_rng(0))
    batch.planes[:] = 99.0

    assert stored_tags(buffer) == {1, 2, 3}


def test_batch_rows_match_real_positions() -> None:
    mcts = MCTS(UniformEvaluator(), MCTSConfig(num_simulations=8), seed=0)
    game = play_self_play_game(mcts, max_plies=12)
    board = game.record.initial_board()

    for move, sample in zip(game.record.moves, game.samples, strict=True):
        buffer = ReplayBuffer(capacity=1)
        buffer.add(sample)
        batch = buffer.sample_batch(1, np.random.default_rng(0))

        assert (batch.planes[0] == sample.planes).all()
        assert (batch.mask[0] == legal_mask(board)).all()
        assert (batch.pi[0] == sample.pi).all()
        assert not batch.pi[0][~batch.mask[0]].any()
        assert batch.z[0] == sample.z
        board.push(move)


# Sample validation


def test_sample_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        Sample(np.zeros((NUM_PLANES, 8, 8), np.float32), INDICES, np.array([1.0], np.float32), z=0.0)


def test_sample_rejects_duplicate_slots() -> None:
    with pytest.raises(ValueError):
        Sample(np.zeros((NUM_PLANES, 8, 8), np.float32), np.array([3, 3], np.int16), SHARES, z=0.0)


def test_sample_rejects_shares_not_summing_to_one() -> None:
    with pytest.raises(ValueError):
        Sample(np.zeros((NUM_PLANES, 8, 8), np.float32), INDICES, np.array([0.5, 0.6], np.float32), z=0.0)


@pytest.mark.parametrize("z", [-1.5, 1.01])
def test_sample_rejects_z_outside_the_value_range(z: float) -> None:
    with pytest.raises(ValueError):
        Sample(np.zeros((NUM_PLANES, 8, 8), np.float32), INDICES, SHARES, z=z)


# MixedBatchSource


def tagged_source(tag: float, count: int) -> ReplayBuffer:
    """A buffer whose every sample carries the same tag, to tell the two sources apart."""
    buffer = ReplayBuffer(capacity=count)
    buffer.extend(make_sample(tag) for _ in range(count))
    return buffer


def test_mixed_rejects_fractions_outside_the_open_unit_interval() -> None:
    source = tagged_source(1.0, 4)
    for fraction in (0.0, 1.0, -0.1, 1.1):
        with pytest.raises(ValueError):
            MixedBatchSource(source, source, fraction)


def test_mixed_batch_keeps_the_batch_size_and_shape() -> None:
    mixed = MixedBatchSource(tagged_source(1.0, 100), tagged_source(2.0, 100), fraction=0.25)
    batch = mixed.sample_batch(16, np.random.default_rng(0))

    assert len(batch) == 16
    assert batch.planes.shape == (16, NUM_PLANES, 8, 8) and batch.mask.shape == (16, NUM_ACTIONS)


def test_mixed_takes_the_requested_fraction_from_the_secondary_source() -> None:
    mixed = MixedBatchSource(tagged_source(1.0, 100), tagged_source(2.0, 100), fraction=0.25)
    rows = [mixed.sample_batch(100, np.random.default_rng(seed)).planes[:, 0, 0, 0] for seed in range(20)]
    share = float((np.concatenate(rows) == 2.0).mean())  # rows are 1.0 (buffer) or 2.0 (dataset)

    assert abs(share - 0.25) < 0.02


def test_mixed_same_seed_gives_the_same_batch() -> None:
    mixed = MixedBatchSource(tagged_source(1.0, 100), tagged_source(2.0, 100), fraction=0.5)
    first = mixed.sample_batch(16, np.random.default_rng(7))
    second = mixed.sample_batch(16, np.random.default_rng(7))

    assert (first.planes == second.planes).all() and (first.z == second.z).all()


def test_mixed_small_batch_all_on_one_side_still_works() -> None:
    mixed = MixedBatchSource(tagged_source(1.0, 100), tagged_source(2.0, 100), fraction=0.99)
    batch = mixed.sample_batch(1, np.random.default_rng(3))

    assert len(batch) == 1
