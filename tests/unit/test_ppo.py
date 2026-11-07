import chess
import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from chess_reinforce.algorithms.ppo import compute_gae, explained_variance, ppo_loss
from chess_reinforce.environment.encoding import encode_board, legal_mask, move_to_index
from chess_reinforce.models.actor_critic import ActorCriticNetwork
from chess_reinforce.models.policy_network import mask_logits

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

REWARDS = [0.0, 0.0, 1.0]
VALUES = [0.2, 0.5, 0.8]


@pytest.mark.parametrize(
    ("gae_lambda", "expected"),
    [
        (1.0, [0.8, 0.5, 0.2]),  # Monte Carlo: z - V
        (0.0, [0.3, 0.3, 0.2]),  # one-step TD errors
        (0.5, [0.5, 0.4, 0.2]),
    ],
)
def test_gae_matches_hand_computation(gae_lambda: float, expected: list[float]) -> None:
    advantages, returns = compute_gae(REWARDS, VALUES, gamma=1.0, gae_lambda=gae_lambda)
    assert advantages == pytest.approx(expected)
    assert returns == pytest.approx([a + v for a, v in zip(expected, VALUES, strict=True)])


def test_gae_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        compute_gae([0.0, 1.0], [0.5], gamma=1.0)


@pytest.fixture
def network() -> ActorCriticNetwork:
    torch.manual_seed(0)
    return ActorCriticNetwork(channels=16, num_layers=2)


@pytest.fixture
def batch(network: ActorCriticNetwork) -> Batch:
    """Two positions, one stored action each, and their log-probs under the current network."""
    boards = [
        chess.Board(),
        chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"),
    ]
    states = torch.from_numpy(np.stack([encode_board(board) for board in boards]))
    masks = torch.from_numpy(np.stack([legal_mask(board) for board in boards]))
    actions = torch.tensor([move_to_index(next(iter(b.legal_moves)), b.turn) for b in boards])
    old_log_probs = log_probs(network, states, masks, actions)
    return states, masks, actions, old_log_probs


def log_probs(network, states, masks, actions) -> torch.Tensor:
    with torch.no_grad():
        logits, _ = network(states)
        return Categorical(logits=mask_logits(logits, masks)).log_prob(actions)


def test_unchanged_policy_has_ratio_one(network: ActorCriticNetwork, batch: Batch) -> None:
    advantages = torch.tensor([1.0, -0.5])
    loss, diagnostics = ppo_loss(network, *batch, advantages, torch.zeros(2), value_coef=0.0, entropy_coef=0.0)
    assert diagnostics["clip_fraction"] == 0.0
    assert diagnostics["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    assert diagnostics["policy_loss"] == pytest.approx(-advantages.mean().item(), abs=1e-6)
    assert loss.item() == pytest.approx(diagnostics["policy_loss"], abs=1e-6)


def test_clipped_ratio_gives_no_policy_gradient(network: ActorCriticNetwork, batch: Batch) -> None:
    states, masks, actions, old_log_probs = batch
    # Pretend the old policy was e times less likely: ratio ≈ 2.7 > 1.2, so every term is clipped.
    loss, diagnostics = ppo_loss(
        network,
        states,
        masks,
        actions,
        old_log_probs - 1.0,
        torch.ones(2),
        torch.zeros(2),
        value_coef=0.0,
        entropy_coef=0.0,
    )
    loss.backward()
    assert diagnostics["clip_fraction"] == 1.0
    assert all(p.grad is None or p.grad.abs().max() == 0 for p in network.policy_head.parameters())


@pytest.mark.parametrize("advantage", [1.0, -1.0])
def test_update_moves_probability_with_advantage_sign(network: ActorCriticNetwork, batch: Batch, advantage: float) -> None:
    states, masks, actions, old_log_probs = batch
    optimizer = torch.optim.SGD(network.parameters(), lr=0.1)
    loss, _ = ppo_loss(network, *batch, torch.full((2,), advantage), torch.zeros(2), value_coef=0.0, entropy_coef=0.0)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    change = log_probs(network, states, masks, actions) - old_log_probs
    assert bool((change * advantage > 0).all())


def test_value_loss_fits_returns(network: ActorCriticNetwork, batch: Batch) -> None:
    returns = torch.tensor([0.6, 0.6])
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-2)
    history = []
    for _ in range(50):
        loss, diagnostics = ppo_loss(network, *batch, torch.zeros(2), returns, entropy_coef=0.0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(diagnostics["value_loss"])
    assert history[-1] < history[0] / 10


def test_explained_variance_handles_single_position() -> None:
    assert explained_variance(torch.tensor([0.3]), torch.tensor([1.0])) == 0.0


def test_diagnostics_are_plain_floats(network: ActorCriticNetwork, batch: Batch) -> None:
    loss, diagnostics = ppo_loss(network, *batch, torch.ones(2), torch.zeros(2))
    assert loss.requires_grad
    assert set(diagnostics) == {"policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction", "explained_variance"}
    assert all(isinstance(value, float) for value in diagnostics.values())
