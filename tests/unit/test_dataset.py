import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from chess_games import GAMES, SAMPLE_GAMES

from chess_reinforce.environment.encoding import NUM_ACTIONS, NUM_PLANES
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.supervised.config import DataConfig
from chess_reinforce.supervised.data_preparation import game_positions
from chess_reinforce.supervised.dataset import FORMAT_VERSION, PositionDataset, gather_ragged
from chess_reinforce.supervised.deduplication import Deduplicator, WeightedPosition, iter_weighted_positions
from chess_reinforce.supervised.shard_writer import ShardWriter
from chess_reinforce.training.alphazero_config import LearnerConfig
from chess_reinforce.training.learner import Learner


@pytest.fixture(scope="module")
def record() -> WeightedPosition:
    return Deduplicator(max_ply=0, weight=float).add(game_positions(GAMES["special"])[0])


@pytest.fixture(scope="module")
def records() -> list[WeightedPosition]:
    """The sample file's records (merged openings with several moves, deep positions), then every ply of the special-moves game."""
    config = DataConfig(min_plies=1, dedup_plies=10, workers=1)
    passthrough = Deduplicator(max_ply=0, weight=float)
    return [w for _, w in iter_weighted_positions(SAMPLE_GAMES, config, seed=0)] + [passthrough.add(p) for p in game_positions(GAMES["special"])]


def make_dataset(directory: Path, records: list[WeightedPosition], shard_size: int, **manifest_changes) -> Path:
    """Shards of the train split and a minimal manifest, as build_dataset.py writes them."""
    writer = ShardWriter(directory / "train", shard_size)
    for r in records:
        writer.add(r)
    shards = writer.close()
    manifest = {"format_version": FORMAT_VERSION, "num_planes": NUM_PLANES, "splits": {"train": {"shards": [dataclasses.asdict(s) for s in shards]}}}
    (directory / "manifest.json").write_text(json.dumps(manifest | manifest_changes))
    return directory


def weighted(record: WeightedPosition, weights: list[float]) -> list[WeightedPosition]:
    return [dataclasses.replace(record, weight=w) for w in weights]


def global_index(dataset: PositionDataset, shards: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return dataset._shards_start[shards] + rows


def shard_and_row(dataset: PositionDataset, global_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shards = np.searchsorted(dataset._shards_start, global_indices, side="right") - 1
    return shards, global_indices - dataset._shards_start[shards]


def test_length_is_the_number_of_records(tmp_path, record):
    dataset = PositionDataset(make_dataset(tmp_path, weighted(record, [1.0] * 7), shard_size=3), "train")
    assert len(dataset) == 7


@pytest.mark.parametrize("shard_size", [3, 2, 1])  # all in one shard, the heavy record alone in its shard, one record per shard
def test_records_are_drawn_in_proportion_to_their_weight(tmp_path, record, shard_size):
    dataset = PositionDataset(make_dataset(tmp_path, weighted(record, [1.0, 1.0, 8.0]), shard_size), "train")
    shards, rows = dataset.sample_indices(100_000, np.random.default_rng(0))
    shares = np.bincount(global_index(dataset, shards, rows), minlength=3) / 100_000
    np.testing.assert_allclose(shares, [0.1, 0.1, 0.8], atol=0.01)


def test_every_index_points_inside_its_shard(tmp_path, record):
    dataset = PositionDataset(make_dataset(tmp_path, weighted(record, [1.0, 5.0, 1.0, 2.0, 1.0]), shard_size=2), "train")
    shards, rows = dataset.sample_indices(10_000, np.random.default_rng(0))
    sizes = np.array([len(s["z"]) for s in dataset._shards])
    assert shards.min() >= 0 and shards.max() < len(sizes)
    assert np.all((rows >= 0) & (rows < sizes[shards]))
    assert set(global_index(dataset, shards, rows)) == set(range(5))  # every record drawn at least once


def test_a_zero_weight_record_is_never_drawn(tmp_path, record):
    dataset = PositionDataset(make_dataset(tmp_path, weighted(record, [1.0, 0.0, 1.0]), shard_size=2), "train")
    shards, rows = dataset.sample_indices(10_000, np.random.default_rng(0))
    assert 1 not in global_index(dataset, shards, rows)


def test_same_seed_gives_the_same_indices(tmp_path, record):
    dataset = PositionDataset(make_dataset(tmp_path, weighted(record, [1.0, 2.0, 3.0, 4.0]), shard_size=2), "train")
    first = dataset.sample_indices(64, np.random.default_rng(42))
    again = dataset.sample_indices(64, np.random.default_rng(42))
    other = dataset.sample_indices(64, np.random.default_rng(43))
    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    assert not np.array_equal(global_index(dataset, *first), global_index(dataset, *other))


def test_batch_size_must_be_positive(tmp_path, record):
    dataset = PositionDataset(make_dataset(tmp_path, weighted(record, [1.0]), shard_size=1), "train")
    with pytest.raises(ValueError, match="batch_size"):
        dataset.sample_indices(0, np.random.default_rng(0))


def test_a_directory_without_manifest_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        PositionDataset(tmp_path, "train")


@pytest.mark.parametrize(("change", "message"), [({"format_version": FORMAT_VERSION + 1}, "format_version"), ({"num_planes": NUM_PLANES + 1}, "num_planes")])
def test_an_old_format_is_refused(tmp_path, record, change, message):
    with pytest.raises(ValueError, match=message):
        PositionDataset(make_dataset(tmp_path, weighted(record, [1.0]), shard_size=1, **change), "train")


def test_an_unknown_split_is_refused(tmp_path, record):
    with pytest.raises(ValueError, match="'val' not in"):
        PositionDataset(make_dataset(tmp_path, weighted(record, [1.0]), shard_size=1), "val")


# Batches


def test_gather_ragged_joins_the_slices_of_the_rows_asked_for():
    offsets = np.array([0, 3, 7, 7, 9])  # record 2 is empty
    flat = np.array([12, 40, 77, 5, 12, 300, 301, 88, 90])
    row_ids, values = gather_ragged(offsets, flat, np.array([3, 0, 2, 3]))
    assert row_ids.tolist() == [0, 0, 1, 1, 1, 3, 3]
    assert values.tolist() == [88, 90, 12, 40, 77, 88, 90]


def test_every_batch_row_matches_the_record_it_came_from(tmp_path, records):
    dataset = PositionDataset(make_dataset(tmp_path, records, shard_size=8), "train")
    rng = np.random.default_rng(0)
    global_indices = np.concatenate([rng.permutation(len(records)), [0, 0, len(records) - 1]])  # any order, repeats included
    batch = dataset.batch(*shard_and_row(dataset, global_indices))
    for row, i in enumerate(global_indices):
        expected = records[i].to_sample()
        np.testing.assert_array_equal(batch.planes[row], records[i].planes)  # exactly what encode_board produced
        assert np.flatnonzero(batch.mask[row]).tolist() == records[i].legal_indices.tolist()
        np.testing.assert_array_equal(batch.pi[row], expected.pi)
        assert batch.z[row] == np.float32(records[i].z)


def test_batch_has_the_shapes_and_dtypes_of_a_replay_buffer_batch(tmp_path, records):
    dataset = PositionDataset(make_dataset(tmp_path, records, shard_size=8), "train")
    batch = dataset.sample_batch(16, np.random.default_rng(0))
    assert len(batch) == 16
    assert batch.planes.shape == (16, NUM_PLANES, 8, 8) and batch.planes.dtype == np.float32
    assert batch.pi.shape == (16, NUM_ACTIONS) and batch.pi.dtype == np.float32
    assert batch.mask.shape == (16, NUM_ACTIONS) and batch.mask.dtype == bool
    assert batch.z.shape == (16,) and batch.z.dtype == np.float32


def test_sample_batch_is_the_batch_of_the_sampled_indices(tmp_path, records):
    dataset = PositionDataset(make_dataset(tmp_path, records, shard_size=8), "train")
    sampled = dataset.sample_batch(32, np.random.default_rng(7))
    expected = dataset.batch(*dataset.sample_indices(32, np.random.default_rng(7)))
    for field in ("planes", "pi", "mask", "z"):
        np.testing.assert_array_equal(getattr(sampled, field), getattr(expected, field))


def test_label_smoothing_spreads_epsilon_over_the_legal_moves(tmp_path, records):
    dataset = PositionDataset(make_dataset(tmp_path, records, shard_size=8), "train", smoothing=0.1)
    global_indices = np.arange(len(records))
    batch = dataset.batch(*shard_and_row(dataset, global_indices))
    np.testing.assert_allclose(batch.pi.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(batch.pi[~batch.mask] == 0)  # illegal moves stay at 0
    for row, record in enumerate(records):
        expected = 0.9 * record.to_sample().pi
        expected[record.legal_indices] += 0.1 / len(record.legal_indices)
        np.testing.assert_allclose(batch.pi[row], expected, atol=1e-6)


def test_smoothing_must_be_in_range(tmp_path, record):
    with pytest.raises(ValueError, match="smoothing"):
        PositionDataset(make_dataset(tmp_path, [record], shard_size=1), "train", smoothing=1.0)


def test_learner_trains_on_a_position_dataset(tmp_path, records):
    dataset = PositionDataset(make_dataset(tmp_path, records, shard_size=8), "train", smoothing=0.1)
    torch.manual_seed(0)
    learner = Learner(AlphaZeroNetwork(channels=16, num_layers=1), LearnerConfig(batch_size=8, warmup_steps=1), total_steps=10, device=torch.device("cpu"))
    diagnostics = learner.train_step(dataset, num_steps=3, rng=np.random.default_rng(0))
    assert learner.steps_done == 3
    assert all(np.isfinite(value) for value in diagnostics.values())
