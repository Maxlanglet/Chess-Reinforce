import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
from chess_games import GAMES, SAMPLE_GAMES

from chess_reinforce.environment.encoding import HALFMOVE_PLANE
from chess_reinforce.supervised.config import DataConfig
from chess_reinforce.supervised.data_preparation import game_positions
from chess_reinforce.supervised.deduplication import Deduplicator, WeightedPosition, iter_weighted_positions
from chess_reinforce.supervised.shard_writer import FIELDS, PACKED_BYTES, ShardWriter, check_shard, load_shard, offsets_of, read_record

CONFIG = DataConfig(min_plies=1, dedup_plies=10, workers=1)  # keeps sample01, sample04 and sample05; seed 0 puts all three in train


def sample_records(workers: int = 1) -> list[WeightedPosition]:
    return [w for _, w in iter_weighted_positions(SAMPLE_GAMES, CONFIG.model_copy(update={"workers": workers}), seed=0)]


@pytest.fixture(scope="module")
def records() -> list[WeightedPosition]:
    """35 records from the sample file (14 merged openings, 21 deep positions), then every ply of the special-moves game."""
    passthrough = Deduplicator(max_ply=0, weight=float)
    special = [passthrough.add(p) for p in game_positions(GAMES["special"])]  # en passant, underpromotion, castling
    return sample_records() + special


def write(directory: Path, records: list[WeightedPosition], shard_size: int) -> list:
    writer = ShardWriter(directory, shard_size)
    for record in records:
        writer.add(record)
    return writer.close()


def read_all(directory: Path, shards: list) -> list[WeightedPosition]:
    return [read_record(load_shard(directory / s.name), i) for s in shards for i in range(s.records)]


def file_hashes(directory: Path) -> dict[str, str]:
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.rglob("*.npy"))}


def test_shards_hold_shard_size_records_and_the_last_one_the_rest(tmp_path, records):
    shards = write(tmp_path, records, shard_size=8)
    assert [s.records for s in shards] == [8] * (len(records) // 8) + [len(records) % 8]
    assert [s.name for s in shards] == [f"shard_{i:04d}" for i in range(len(shards))]
    assert sorted(p.name for p in tmp_path.iterdir()) == [s.name for s in shards]  # no .tmp left behind


def test_exact_multiple_of_shard_size_writes_no_empty_shard(tmp_path, records):
    shards = write(tmp_path, records[:16], shard_size=8)
    assert [s.records for s in shards] == [8, 8]


def test_closing_an_empty_writer_writes_nothing(tmp_path):
    assert ShardWriter(tmp_path, shard_size=8).close() == []
    assert list(tmp_path.iterdir()) == []


def test_every_record_reads_back_exactly(tmp_path, records):
    shards = write(tmp_path, records, shard_size=8)
    for original, back in zip(records, read_all(tmp_path, shards), strict=True):
        assert back.planes.dtype == np.float32
        np.testing.assert_array_equal(back.planes, original.planes)
        np.testing.assert_array_equal(back.legal_indices, original.legal_indices)
        np.testing.assert_array_equal(back.move_counts, original.move_counts)
        assert back.z == np.float32(original.z)  # Batch.z is float32: nothing the network sees is lost
        assert back.weight == np.float32(original.weight)


def test_records_read_back_are_valid_samples(tmp_path, records):
    shards = write(tmp_path, records, shard_size=8)
    for back in read_all(tmp_path, shards):
        back.to_sample()  # Sample.__post_init__ checks the shapes, that the policy sums to 1 and that z is in [-1, 1]


def test_files_have_the_planned_dtypes_and_shapes(tmp_path, records):
    shards = write(tmp_path, records, shard_size=8)
    shard = load_shard(tmp_path / shards[0].name)
    assert set(shard) == set(FIELDS)
    n = shards[0].records
    expected = {
        "planes": (np.uint8, (n, PACKED_BYTES)),
        "halfmove": (np.uint8, (n,)),
        "legal_offsets": (np.int64, (n + 1,)),
        "policy_offsets": (np.int64, (n + 1,)),
        "z": (np.float32, (n,)),
        "weight": (np.float32, (n,)),
    }
    for field, (dtype, shape) in expected.items():
        assert shard[field].dtype == dtype and shard[field].shape == shape, field
    assert shard["legal"].dtype == shard["policy_moves"].dtype == np.int16
    assert shard["policy_counts"].dtype == np.uint32


def test_shards_are_memory_mapped(tmp_path, records):
    shards = write(tmp_path, records, shard_size=8)
    assert all(isinstance(array, np.memmap) for array in load_shard(tmp_path / shards[0].name).values())


def test_every_written_shard_passes_its_checks(tmp_path, records):
    shards = write(tmp_path, records, shard_size=8)
    for s in shards:
        check_shard(load_shard(tmp_path / s.name))


def test_policy_keeps_only_the_moves_played(tmp_path, records):
    shards = write(tmp_path, records, shard_size=len(records))
    shard = load_shard(tmp_path / shards[0].name)
    assert len(shard["policy_moves"]) == sum(np.count_nonzero(w.move_counts) for w in records)
    assert np.diff(shard["policy_offsets"]).max() > 1  # the merged position at ply 2: sample01 left the other two there
    assert len(shard["legal"]) == sum(len(w.legal_indices) for w in records)


def test_total_weight_is_the_sum_of_the_weights(tmp_path, records):
    shards = write(tmp_path, records, shard_size=8)
    assert sum(s.total_weight for s in shards) == pytest.approx(sum(w.weight for w in records))
    last = shards[-1].records
    assert shards[-1].total_weight == pytest.approx(sum(w.weight for w in records[-last:]))
    assert max(w.weight for w in records) == pytest.approx(math.sqrt(3))  # the merged openings: plies 0 to 2 are in all three games


def test_same_records_give_identical_files(tmp_path, records):
    write(tmp_path / "a", records, shard_size=8)
    write(tmp_path / "b", records, shard_size=8)
    assert file_hashes(tmp_path / "a") == file_hashes(tmp_path / "b")


def test_shards_do_not_depend_on_the_number_of_workers(tmp_path):
    write(tmp_path / "one", sample_records(workers=1), shard_size=8)
    write(tmp_path / "two", sample_records(workers=2), shard_size=8)
    assert file_hashes(tmp_path / "one") == file_hashes(tmp_path / "two")


def test_a_crash_while_writing_leaves_no_shard(tmp_path, records, monkeypatch):
    real_save, calls = np.save, []

    def failing_save(path, array):
        calls.append(path)
        if len(calls) == 3:
            raise OSError("disk full")
        real_save(path, array)

    monkeypatch.setattr(np, "save", failing_save)
    writer = ShardWriter(tmp_path, shard_size=8)
    with pytest.raises(OSError, match="disk full"):
        for record in records:
            writer.add(record)
    assert not (tmp_path / "shard_0000").exists()
    assert (tmp_path / "shard_0000.tmp").exists()

    monkeypatch.setattr(np, "save", real_save)
    shards = write(tmp_path, records, shard_size=8)  # a new build replaces the leftover .tmp
    assert not (tmp_path / "shard_0000.tmp").exists()
    assert len(read_all(tmp_path, shards)) == len(records)


def test_an_existing_shard_is_never_overwritten(tmp_path, records):
    write(tmp_path, records, shard_size=8)
    with pytest.raises(FileExistsError):
        write(tmp_path, records, shard_size=8)


def test_shard_size_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="shard_size"):
        ShardWriter(tmp_path, shard_size=0)


def test_a_clock_that_does_not_fit_in_a_byte_is_rejected(tmp_path, records):
    planes = records[0].planes.copy()
    planes[HALFMOVE_PLANE] = 3.0  # a clock of 300
    with pytest.raises(ValueError, match="uint8"):
        ShardWriter(tmp_path, shard_size=8).add(WeightedPosition(planes, records[0].legal_indices, records[0].move_counts, 0.0, 1.0))


def test_offsets_of_ragged_arrays():
    offsets = offsets_of([np.arange(3), np.arange(4), np.arange(2)])
    assert offsets.dtype == np.int64
    assert offsets.tolist() == [0, 3, 7, 9]
    assert offsets_of([]).tolist() == [0]


def test_check_shard_rejects_inconsistent_offsets(tmp_path, records):
    shards = write(tmp_path, records, shard_size=8)
    shard = load_shard(tmp_path / shards[0].name, mmap=False)
    broken = shard | {"legal_offsets": shard["legal_offsets"][:-1]}
    with pytest.raises(ValueError, match="legal_offsets"):
        check_shard(broken)
    broken = shard | {"policy_counts": np.zeros_like(shard["policy_counts"])}
    with pytest.raises(ValueError, match="positive"):
        check_shard(broken)
