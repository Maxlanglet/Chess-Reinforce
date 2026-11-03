import torch
from torch import nn
from torch.distributions import Categorical

from chess_reinforce.models.actor_critic import ActorCriticNetwork
from chess_reinforce.models.policy_network import mask_logits


class PPOError(Exception):
    pass


class ComputeGAEError(PPOError, ValueError):
    pass


def compute_gae(rewards: list[float], values: list[float], gamma: float, gae_lambda: float = 0.95, last_value: float = 0.0) -> tuple[list[float], list[float]]:
    """Return (advantages, returns) for one game, from the agent's perspective.

    rewards[t] and values[t] belong to the agent's t-th position; the value after the last
    position is 0. Loop backwards over t.
    """

    if len(rewards) != len(values):
        raise ComputeGAEError(f"len(values) != len(rewards), got {len(values)} and {len(rewards)}")

    advantages = [0.0] * len(values)
    gae: float = 0.0
    next_value = last_value
    for t in reversed(range(len(values))):
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * gae_lambda * gae
        advantages[t] = gae
        next_value = values[t]

    returns = [advantage + value for advantage, value in zip(advantages, values, strict=True)]

    return advantages, returns


def explained_variance(values: torch.Tensor, returns: torch.Tensor) -> float:
    """1 = the critic predicts returns perfectly, 0 = no better than predicting the mean."""
    if returns.numel() < 2:
        return 0.0
    variance = returns.var()
    if variance == 0:
        return 0.0
    return (1 - (returns - values).var() / variance).item()


def ppo_loss(
    network: ActorCriticNetwork,
    states: torch.Tensor,
    masks: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    clip_epsilon: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.001,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return the total loss and diagnostics (policy_loss, value_loss, entropy, approx_kl, clip_fraction)."""

    logits, values = network(states)
    distribution = Categorical(logits=mask_logits(logits, masks))

    new_log_probs = distribution.log_prob(actions)

    ratio = torch.exp(new_log_probs - old_log_probs)
    clipped_ratio = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon)
    policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

    value_loss = nn.functional.mse_loss(values, returns)
    entropy = distribution.entropy().mean()
    total = policy_loss + value_coef * value_loss - entropy_coef * entropy

    with torch.no_grad():
        diagnostics = {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "approx_kl": (old_log_probs - new_log_probs).mean().item(),
            "clip_fraction": ((ratio - 1).abs() > clip_epsilon).float().mean().item(),
            "explained_variance": explained_variance(values, returns),
        }

    return total, diagnostics
