import torch
from torch import nn

from chess_reinforce.environment.encoding import NUM_MOVE_TYPES
from chess_reinforce.models.blocks import conv_layers


class PolicyNetworkError(Exception):
    pass


class WrongDimensionError(PolicyNetworkError):
    pass


class PolicyNetwork(nn.Module):
    """Maps the encoded boards (batch, 20, 8, 8) to move the logits (batch, 4672)."""

    def __init__(self, channels: int = 64, num_layers: int = 4) -> None:
        super().__init__()
        if num_layers < 1:
            raise PolicyNetworkError(f"Expected at least one layer, got {num_layers}")

        self.body = conv_layers(channels, num_layers)
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, NUM_MOVE_TYPES, kernel_size=1),
            nn.Flatten(),
        )

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        if len(planes.size()) != 4:
            raise WrongDimensionError(f"Wrong input dimensions, expect 4 got {len(planes.size())}")
        x = self.body(planes)
        x = self.policy_head(x)
        return x

    def policy_logits(self, planes: torch.Tensor) -> torch.Tensor:
        return self(planes)


def mask_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, float("-inf"))
