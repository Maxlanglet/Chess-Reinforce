import torch
from torch import nn

from chess_reinforce.algorithms.ppo import explained_variance
from chess_reinforce.models.policy_network import mask_logits


class AlphaZeroLossError(Exception):
    pass


def alphazero_loss(
    logits: torch.Tensor,
    values: torch.Tensor,
    masks: torch.Tensor,
    pi: torch.Tensor,
    z: torch.Tensor,
    value_coef: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:

    if values.shape != z.shape:
        raise AlphaZeroLossError(f"values {tuple(values.shape)} and z {tuple(z.shape)} must have the same shape")
    if not masks.any(dim=1).all():
        raise AlphaZeroLossError("every position needs at least one legal move")
    if pi.masked_select(~masks).any():
        raise AlphaZeroLossError("pi puts probability on illegal moves")

    masked_logits = mask_logits(logits, masks)
    log_probs = torch.log_softmax(masked_logits, dim=1).masked_fill(~masks, 0.0)

    policy_loss = -(pi * log_probs).sum(dim=1).mean()
    value_loss = nn.functional.mse_loss(values, z)
    total = policy_loss + value_coef * value_loss

    with torch.no_grad():
        target_entropy = -torch.special.xlogy(pi, pi).sum(dim=1).mean()
        # pi often has tied visit counts, so any of its maximal moves counts as a hit
        predicted_pi = pi.gather(1, masked_logits.argmax(dim=1, keepdim=True)).squeeze(1)
        top1 = (predicted_pi == pi.max(dim=1).values).float().mean()
        diagnostics = {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "policy_kl": (policy_loss - target_entropy).item(),  # 0 when p == pi; the policy loss itself can't go below H(pi)
            "policy_entropy": -(log_probs.exp() * log_probs).sum(dim=1).mean().item(),
            "target_entropy": target_entropy.item(),
            "policy_top1": top1.item(),
            "explained_variance": explained_variance(values, z),
        }

    return total, diagnostics
