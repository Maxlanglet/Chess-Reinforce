from pathlib import Path

import chess
import numpy as np
import pytest
import torch
from pydantic import ValidationError
from sample_datasets import make_dataset
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch import nn

from chess_reinforce.agents.factory import build_agent
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.supervised.config import SupervisedConfig, load_config
from chess_reinforce.supervised.dataset import PositionDataset
from chess_reinforce.supervised.trainer import ValidationSet, train, validate
from chess_reinforce.training import trainer as self_play_trainer
from chess_reinforce.training.alphazero_config import AlphaZeroConfig
from chess_reinforce.training.learner import LearnerError

CPU = torch.device("cpu")
BATCH_SIZE = 8
TOTAL_STEPS = 6  # validations at 2, 4, 6; checkpoints at 4 and 6 (the final one)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory, records) -> PositionDataset:
    return PositionDataset(make_dataset(tmp_path_factory.mktemp("data"), records, shard_size=50), "train")


def tiny_network(seed: int = 0) -> AlphaZeroNetwork:
    torch.manual_seed(seed)
    return AlphaZeroNetwork(channels=16, num_layers=1)


# Validation


def test_no_grad_alone_lets_batch_norm_learn(dataset):
    """The trap validate() avoids: without eval(), a forward pass under no_grad still moves the running statistics."""
    network = tiny_network().train()
    batch_norm = next(m for m in network.modules() if isinstance(m, nn.BatchNorm2d))
    before = batch_norm.running_mean.clone()

    with torch.no_grad():
        network(torch.from_numpy(dataset.sample_batch(16, np.random.default_rng(0)).planes))

    assert not torch.equal(before, batch_norm.running_mean)


def test_validation_changes_nothing(dataset):
    network = tiny_network().train()
    before = {name: tensor.clone() for name, tensor in network.state_dict().items()}  # batch-norm buffers included

    validate(network, ValidationSet.draw(dataset, 64, seed=0), batch_size=16, device=CPU)

    assert network.training
    assert all(torch.equal(before[name], tensor) for name, tensor in network.state_dict().items())


def test_metrics_do_not_depend_on_batch_size(dataset):
    network = tiny_network()
    validation = ValidationSet.draw(dataset, 100, seed=0)

    small = validate(network, validation, batch_size=7, device=CPU)
    whole = validate(network, validation, batch_size=100, device=CPU)

    assert small.keys() == {"policy_loss", "value_loss", "policy_top1", "explained_variance"}
    assert small == pytest.approx(whole, rel=1e-5)


def test_validation_set_is_reproducible(dataset):
    first = ValidationSet.draw(dataset, 50, seed=3)
    second = ValidationSet.draw(dataset, 50, seed=3)

    assert np.array_equal(first.shards, second.shards) and np.array_equal(first.rows, second.rows)
    assert [len(batch) for batch in first.batches(16)] == [16, 16, 16, 2]


# Training runs


def smoke(directory: Path, records: list, *overrides: str) -> tuple[SupervisedConfig, Path]:
    """A tiny run on the sample games: train and val splits hold the same records, epochs chosen to give TOTAL_STEPS steps."""
    data = make_dataset(directory / "data", records, shard_size=50, splits=("train", "val"))
    epochs = (TOTAL_STEPS - 0.5) * BATCH_SIZE / len(records)  # ceil(5.5) = 6, away from float rounding at a whole number
    source = directory / "smoke.toml"
    source.write_text(f"""
epochs = {epochs}
dataset = "{data.name}"
validate_every = 2
checkpoint_every = 4
val_positions = 16
output_dir = "{(directory / "runs").as_posix()}"

[data]
dataset_dir = "{data.parent.as_posix()}"

[network]
channels = 8
num_layers = 1

[learner]
batch_size = {BATCH_SIZE}
warmup_steps = 1
""")
    return load_config(source, overrides), source


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory, records) -> Path:
    return train(*smoke(tmp_path_factory.mktemp("smoke"), records), device=CPU)


def load(path: Path) -> dict:
    return torch.load(path, map_location=CPU, weights_only=True)


def test_run_writes_config_events_and_checkpoints(run_dir):
    assert (run_dir / "config.toml").exists() and (run_dir / "config.resolved.json").exists()
    assert any(run_dir.glob("events.out.tfevents*"))
    assert sorted(path.name for path in run_dir.glob("checkpoint_*.pt")) == ["checkpoint_000004.pt", "checkpoint_000006.pt"]
    assert load(run_dir / "checkpoint_000006.pt")["steps_done"] == TOTAL_STEPS


def test_tensorboard_has_validation_from_step_0_and_training_after_each_chunk(run_dir):
    events = EventAccumulator(str(run_dir))
    events.Reload()

    def steps(tag: str) -> list[int]:
        return [event.step for event in events.Scalars(tag)]

    for name in ("policy_loss", "value_loss", "policy_top1", "explained_variance"):
        assert steps(f"val/{name}") == [0, 2, 4, 6]
    for name in ("policy_loss", "value_loss", "policy_top1", "learning_rate", "epoch"):
        assert steps(f"learn/{name}") == [2, 4, 6]


@pytest.mark.parametrize("spec", ["policy:{}", "mcts:{}@4"])
def test_checkpoint_plays(run_dir, spec):
    agent = build_agent(spec.format(run_dir / "checkpoint_000006.pt"), seed=0, device=CPU)
    board = chess.Board()

    assert agent.select_action(board) in board.legal_moves


def test_checkpoint_warm_starts_self_play(run_dir):
    checkpoint = run_dir / "checkpoint_000006.pt"
    config = AlphaZeroConfig.model_validate({"network": {"channels": 8, "num_layers": 1}, "init_checkpoint": checkpoint})

    network = self_play_trainer.build_network(config, CPU)

    saved = load(checkpoint)["network"]
    assert all(torch.equal(saved[name], value) for name, value in network.state_dict().items())


def test_bad_warmup_fails_before_the_run_directory_exists(tmp_path, records):
    config, source = smoke(tmp_path, records, "learner.warmup_steps=100")

    with pytest.raises(LearnerError):
        train(config, source, device=CPU)
    assert not (tmp_path / "runs").exists()


def test_checkpoints_must_land_on_validations():
    with pytest.raises(ValidationError, match="multiple of validate_every"):
        SupervisedConfig(validate_every=2, checkpoint_every=3)
