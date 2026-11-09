import math

import numpy as np
import pytest
import torch

from chess_reinforce.algorithms.alphazero_loss import AlphaZeroLossError, alphazero_loss
from chess_reinforce.algorithms.evaluator import UniformEvaluator
from chess_reinforce.algorithms.mcts import MCTS
from chess_reinforce.algorithms.mcts_config import MCTSConfig
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.training.replay_buffer import ReplayBuffer
from chess_reinforce.training.self_play_mcts import play_self_play_game

# Two positions, five actions; position 0 has 3 legal moves, position 1 has 2.
MASKS = torch.tensor([[True, True, True, False, False], [False, True, False, True, False]])
PI = torch.tensor([[0.2, 0.5, 0.3, 0.0, 0.0], [0.0, 0.9, 0.0, 0.1, 0.0]])
Z = torch.tensor([1.0, -1.0])


def test_hand_computed_value() -> None:
    logits = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0]])
    masks = torch.tensor([[True, True, False, False, False]])  # p = [0.5, 0.5]
    pi = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]])

    total, diagnostics = alphazero_loss(logits, torch.tensor([0.5]), masks, pi, torch.tensor([1.0]), value_coef=2.0)

    assert diagnostics["policy_loss"] == pytest.approx(math.log(2))
    assert diagnostics["value_loss"] == pytest.approx(0.25)
    assert total.item() == pytest.approx(math.log(2) + 2.0 * 0.25)


def test_perfect_prediction_reaches_the_entropy_floor() -> None:
    logits = torch.where(MASKS, PI.clamp_min(1e-12).log(), torch.tensor(7.0))  # illegal logits are large on purpose

    _, diagnostics = alphazero_loss(logits, Z.clone(), MASKS, PI, Z)

    assert diagnostics["policy_kl"] == pytest.approx(0.0, abs=1e-6)
    assert diagnostics["policy_loss"] == pytest.approx(diagnostics["target_entropy"])
    assert diagnostics["value_loss"] == pytest.approx(0.0)
    assert diagnostics["policy_top1"] == 1.0


def test_illegal_logits_do_not_change_the_loss() -> None:
    logits = torch.randn(2, 5)
    shifted = logits.clone()
    shifted[~MASKS] = 1e6

    first, _ = alphazero_loss(logits, torch.zeros(2), MASKS, PI, Z)
    second, _ = alphazero_loss(shifted, torch.zeros(2), MASKS, PI, Z)

    assert first.item() == pytest.approx(second.item())


def test_policy_gradient_is_p_minus_pi() -> None:
    logits = torch.randn(2, 5, requires_grad=True)

    total, _ = alphazero_loss(logits, torch.zeros(2), MASKS, PI, Z, value_coef=0.0)
    total.backward()

    p = torch.softmax(logits.detach().masked_fill(~MASKS, float("-inf")), dim=1)
    expected = torch.where(MASKS, (p - PI) / 2, torch.tensor(0.0))  # / batch size, from the mean
    assert torch.isfinite(logits.grad).all()
    assert torch.allclose(logits.grad, expected, atol=1e-6)


def test_value_gradient() -> None:
    values = torch.tensor([0.5, 0.0], requires_grad=True)

    total, _ = alphazero_loss(torch.zeros(2, 5), values, MASKS, PI, Z, value_coef=1.0)
    total.backward()

    assert torch.allclose(values.grad, 2 * (values.detach() - Z) / 2)  # d/dv mean((v - z)^2)


def test_rejects_pi_on_illegal_moves() -> None:
    bad_pi = PI.clone()
    bad_pi[0, 4] = 0.1
    with pytest.raises(AlphaZeroLossError):
        alphazero_loss(torch.zeros(2, 5), torch.zeros(2), MASKS, bad_pi, Z)


def test_rejects_a_position_without_legal_moves() -> None:
    masks = MASKS.clone()
    masks[1] = False
    pi = PI.clone()
    pi[1] = 0.0
    with pytest.raises(AlphaZeroLossError):
        alphazero_loss(torch.zeros(2, 5), torch.zeros(2), masks, pi, Z)


def test_rejects_values_with_an_extra_dimension() -> None:
    with pytest.raises(AlphaZeroLossError):
        alphazero_loss(torch.zeros(2, 5), torch.zeros(2, 1), MASKS, PI, Z)


def test_real_batch_through_the_network() -> None:
    torch.manual_seed(0)
    mcts = MCTS(UniformEvaluator(), MCTSConfig(num_simulations=8), seed=0)
    buffer = ReplayBuffer(capacity=100)
    buffer.extend(play_self_play_game(mcts, max_plies=10).samples)
    batch = buffer.sample_batch(8, np.random.default_rng(0))

    network = AlphaZeroNetwork(channels=8, num_layers=1)
    logits, values = network(torch.from_numpy(batch.planes))
    total, diagnostics = alphazero_loss(logits, values, torch.from_numpy(batch.mask), torch.from_numpy(batch.pi), torch.from_numpy(batch.z))
    total.backward()

    assert torch.isfinite(total)
    assert all(math.isfinite(value) for value in diagnostics.values())
    assert network.policy_head[-2].weight.grad is not None  # the last conv before Flatten
    assert network.value_head[-2].weight.grad is not None  # the last Linear before Tanh
