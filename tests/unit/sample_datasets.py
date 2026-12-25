"""Small datasets built from the sample games, written to disk as build_dataset.py writes them."""

import dataclasses
import json
from pathlib import Path

from chess_games import GAMES, SAMPLE_GAMES

from chess_reinforce.environment.encoding import NUM_PLANES
from chess_reinforce.supervised.config import DataConfig
from chess_reinforce.supervised.data_preparation import game_positions
from chess_reinforce.supervised.dataset import FORMAT_VERSION
from chess_reinforce.supervised.deduplication import Deduplicator, WeightedPosition, iter_weighted_positions
from chess_reinforce.supervised.shard_writer import ShardWriter


def sample_records() -> list[WeightedPosition]:
    """The sample file's records (merged openings with several moves, deep positions), then every ply of the special-moves game."""
    config = DataConfig(min_plies=1, dedup_plies=10, workers=1)
    passthrough = Deduplicator(max_ply=0, weight=float)
    return [w for _, w in iter_weighted_positions(SAMPLE_GAMES, config, seed=0)] + [passthrough.add(p) for p in game_positions(GAMES["special"])]


def make_dataset(directory: Path, records: list[WeightedPosition], shard_size: int, splits: tuple[str, ...] = ("train",), **manifest_changes) -> Path:
    """The same records in each split, and a minimal manifest, as build_dataset.py writes them."""
    manifest_splits = {}
    for split in splits:
        writer = ShardWriter(directory / split, shard_size)
        for r in records:
            writer.add(r)
        manifest_splits[split] = {"shards": [dataclasses.asdict(s) for s in writer.close()]}
    manifest = {"format_version": FORMAT_VERSION, "num_planes": NUM_PLANES, "splits": manifest_splits}
    (directory / "manifest.json").write_text(json.dumps(manifest | manifest_changes))
    return directory
