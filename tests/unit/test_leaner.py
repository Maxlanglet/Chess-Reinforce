import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from chess_reinforce.algorithms.evaluator import UniformEvaluator
from chess_reinforce.algorithms.mcts import MCTS
from chess_reinforce.algorithms.mcts_config import MCTSConfig
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.training.alphazero_config import LearnerConfig
from chess_reinforce.training.learner import Learner, LearnerError, build_optimizer, lr_factor
from chess_reinforce.training.replay_buffer import ReplayBuffer
from chess_reinforce.training.self_play_mcts import play_self_play_game

CPU = torch.device("cpu")


def real_buffer(plies: int, seed: int = 0) -> ReplayBuffer:
    """Real positions and MCTS targets, with z set to +1/-1 so the value head has something to learn."""
    mcts = MCTS(UniformEvaluator(), MCTSConfig(num_simulations=8), seed=seed)
    game = play_self_play_game(mcts, max_plies=plies)
    buffer = ReplayBuffer(capacity=plies)
    for i, sample in enumerate(game.samples):
        buffer.add(replace(sample, z=1.0 if i % 3 == 0 else -1.0))
    return buffer


def tiny_network(seed: int = 0) -> AlphaZeroNetwork:
    torch.manual_seed(seed)
    return AlphaZeroNetwork(channels=16, num_layers=1)


# Learning-rate schedule


def test_warmup_ramps_up_linearly() -> None:
    assert lr_factor(0, warmup_steps=10, total_steps=100, min_ratio=0.1) == pytest.approx(0.1)
    assert lr_factor(4, warmup_steps=10, total_steps=100, min_ratio=0.1) == pytest.approx(0.5)
    assert lr_factor(10, warmup_steps=10, total_steps=100, min_ratio=0.1) == pytest.approx(1.0)


def test_cosine_reaches_the_midpoint_halfway() -> None:
    assert lr_factor(55, warmup_steps=10, total_steps=100, min_ratio=0.1) == pytest.approx((1 + 0.1) / 2)


def test_schedule_stays_at_the_floor_after_total_steps() -> None:
    assert lr_factor(100, warmup_steps=10, total_steps=100, min_ratio=0.1) == pytest.approx(0.1)
    assert lr_factor(10_000, warmup_steps=10, total_steps=100, min_ratio=0.1) == pytest.approx(0.1)


def test_no_warmup_starts_at_the_full_rate() -> None:
    assert lr_factor(0, warmup_steps=0, total_steps=100, min_ratio=0.0) == pytest.approx(1.0)


def test_warmup_must_be_shorter_than_training() -> None:
    with pytest.raises(LearnerError):
        Learner(tiny_network(), LearnerConfig(warmup_steps=100), total_steps=100, device=CPU)


# Optimizer


def test_no_weight_decay_on_biases_and_batch_norm() -> None:
    network = tiny_network()
    decay, no_decay = build_optimizer(network, LearnerConfig(weight_decay=1e-4)).param_groups

    assert decay["weight_decay"] == 1e-4 and no_decay["weight_decay"] == 0.0
    assert all(p.ndim > 1 for p in decay["params"])
    assert all(p.ndim <= 1 for p in no_decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(network.parameters()))


# Training steps


def test_train_step_updates_weights_and_leaves_eval_mode() -> None:
    network = tiny_network()
    before = [p.detach().clone() for p in network.parameters()]
    learner = Learner(network, LearnerConfig(batch_size=8, warmup_steps=0), total_steps=10, device=CPU)

    diagnostics = learner.train_step(real_buffer(16), num_steps=3, rng=np.random.default_rng(0))

    assert not network.training
    assert learner.steps_done == 3
    assert any(not torch.equal(b, p) for b, p in zip(before, network.parameters(), strict=True))
    assert all(math.isfinite(value) for value in diagnostics.values())


def test_learning_rate_follows_the_schedule() -> None:
    config = LearnerConfig(batch_size=8, learning_rate=1e-3, warmup_steps=4, min_lr_ratio=0.1)
    learner = Learner(tiny_network(), config, total_steps=20, device=CPU)
    learner.train_step(real_buffer(16), num_steps=4, rng=np.random.default_rng(0))

    assert learner.scheduler.get_last_lr()[0] == pytest.approx(1e-3)  # warmup done: full rate for step 4


def test_tiny_max_grad_norm_clips_every_step() -> None:
    config = LearnerConfig(batch_size=8, warmup_steps=0, max_grad_norm=1e-6)
    learner = Learner(tiny_network(), config, total_steps=10, device=CPU)

    diagnostics = learner.train_step(real_buffer(16), num_steps=2, rng=np.random.default_rng(0))

    assert diagnostics["grad_clipped"] == 1.0


def test_same_seeds_give_the_same_weights() -> None:
    def trained() -> list[torch.Tensor]:
        learner = Learner(tiny_network(seed=1), LearnerConfig(batch_size=8, warmup_steps=0), total_steps=10, device=CPU)
        learner.train_step(real_buffer(16), num_steps=3, rng=np.random.default_rng(5))
        return [p.detach() for p in learner._network.parameters()]

    assert all(torch.equal(a, b) for a, b in zip(trained(), trained(), strict=True))


def test_rejects_zero_steps() -> None:
    learner = Learner(tiny_network(), LearnerConfig(batch_size=8, warmup_steps=0), total_steps=10, device=CPU)
    with pytest.raises(LearnerError):
        learner.train_step(real_buffer(16), num_steps=0, rng=np.random.default_rng(0))


def test_kl_threshold_stops_the_iteration_early() -> None:
    config = LearnerConfig(batch_size=8, warmup_steps=0, kl_threshold=1e-9)
    learner = Learner(tiny_network(), config, total_steps=10, device=CPU)

    diagnostics = learner.train_step(real_buffer(16), num_steps=10, rng=np.random.default_rng(0))

    assert 4 <= learner.steps_done < 10  # the check needs at least 4 steps, then fires on the first crossing
    assert diagnostics["policy_kl"] > 1e-9


def test_kl_threshold_disabled_runs_every_step() -> None:
    learner = Learner(tiny_network(), LearnerConfig(batch_size=8, warmup_steps=0, kl_threshold=None), total_steps=10, device=CPU)

    learner.train_step(real_buffer(16), num_steps=10, rng=np.random.default_rng(0))

    assert learner.steps_done == 10


# The overfit test: if the pipeline can't memorise 24 positions, something between buffer and optimizer is broken


def test_overfits_a_tiny_buffer() -> None:
    buffer = real_buffer(24)
    torch.manual_seed(0)
    network = AlphaZeroNetwork(channels=32, num_layers=2)
    config = LearnerConfig(batch_size=len(buffer), learning_rate=3e-3, weight_decay=0.0, warmup_steps=0, min_lr_ratio=1.0)
    learner = Learner(network, config, total_steps=400, device=CPU)
    rng = np.random.default_rng(0)

    first = learner.train_step(buffer, num_steps=1, rng=rng)
    learner.train_step(buffer, num_steps=398, rng=rng)
    last = learner.train_step(buffer, num_steps=1, rng=rng)

    assert last["policy_kl"] < 0.1 * first["policy_kl"]
    assert last["value_loss"] < 0.05
    assert last["policy_top1"] > 0.9
