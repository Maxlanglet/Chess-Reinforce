import numpy as np
import pytest
import torch
from sample_datasets import make_dataset
from torch import nn

from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.supervised.dataset import PositionDataset
from chess_reinforce.supervised.trainer import ValidationSet, validate

CPU = torch.device("cpu")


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
