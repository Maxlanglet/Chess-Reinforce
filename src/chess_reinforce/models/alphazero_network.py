import torch
from torch import nn

from chess_reinforce.environment.encoding import NUM_MOVE_TYPES, NUM_PLANES
from chess_reinforce.models.actor_critic import BOARD_SQUARES
from chess_reinforce.models.blocks import conv_bn_relu
from chess_reinforce.models.residual_block import ResidualBlock


class AlphaZeroNetworkError(Exception):
    pass


class AZWrongDimensionError(AlphaZeroNetworkError):
    pass


class AlphaZeroNetwork(nn.Module):
    """Maps the encoded boards (batch, 20, 8, 8) to move the logits (batch, 4672) and a value (batch,)."""

    def __init__(self, channels: int = 64, num_layers: int = 6, value_channels: int = 4, value_hidden: int = 64) -> None:
        super().__init__()
        if num_layers < 1:
            raise AlphaZeroNetworkError(f"Expected at least one ResBlock layer, got {num_layers}")

        self.stem = conv_bn_relu(NUM_PLANES, channels, 3)

        res_blocks: list[ResidualBlock] = []
        for _ in range(num_layers):
            res_blocks += [ResidualBlock(channels)]

        self.tower = nn.Sequential(*res_blocks)
        self.policy_head = nn.Sequential(
            conv_bn_relu(channels, channels, 3),
            nn.Conv2d(channels, NUM_MOVE_TYPES, kernel_size=1, bias=False),
            nn.Flatten(),
        )
        self.value_head = nn.Sequential(  # +1 is always good for the agent, -1 is the inverse
            conv_bn_relu(channels, value_channels, 1), nn.Flatten(), nn.Linear(value_channels * BOARD_SQUARES, value_hidden), nn.ReLU(), nn.Linear(value_hidden, 1), nn.Tanh()
        )

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        if len(planes.size()) != 4:
            raise AZWrongDimensionError(f"Wrong input dimensions, expect 4 got {len(planes.size())}")

        shared = self.stem(planes)
        shared = self.tower(shared)
        move = self.policy_head(shared)
        value = self.value_head(shared).squeeze(-1)  # turn the dimensions from (B, 1) to (B,)
        return move, value

    def policy_logits(self, planes: torch.Tensor) -> torch.Tensor:
        logits, _ = self(planes)
        return logits
