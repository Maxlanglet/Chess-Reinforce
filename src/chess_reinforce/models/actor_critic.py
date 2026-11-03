import torch
from torch import nn

from chess_reinforce.environment.encoding import NUM_MOVE_TYPES
from chess_reinforce.models.blocks import conv_layers

BOARD_SQUARES = 64


class ActorCriticError(Exception):
    pass


class ActorWrongDimensionError(ActorCriticError):
    pass


class ActorCriticNetwork(nn.Module):
    """Maps the encoded boards (batch, 20, 8, 8) to move the logits (batch, 4672) and a value (batch,)."""

    def __init__(self, channels: int = 64, num_layers: int = 4, value_channels: int = 4, value_hidden: int = 64) -> None:
        super().__init__()
        if num_layers < 1:
            raise ActorCriticError(f"Expected at least one layer, got {num_layers}")

        self.body = conv_layers(channels, num_layers)
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, NUM_MOVE_TYPES, kernel_size=1),
            nn.Flatten(),
        )
        self.value_head = nn.Sequential(  # +1 is always good for the agent, -1 is the inverse
            nn.Conv2d(channels, value_channels, kernel_size=1), nn.ReLU(), nn.Flatten(), nn.Linear(value_channels * BOARD_SQUARES, value_hidden), nn.ReLU(), nn.Linear(value_hidden, 1), nn.Tanh()
        )

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        if len(planes.size()) != 4:
            raise ActorWrongDimensionError(f"Wrong input dimensions, expect 4 got {len(planes.size())}")

        shared = self.body(planes)
        move = self.policy_head(shared)
        value = self.value_head(shared).squeeze(-1)  # turn the dimensions from (B, 1) to (B,)
        return move, value

    def policy_logits(self, planes: torch.Tensor) -> torch.Tensor:
        logits, _ = self(planes)
        return logits
