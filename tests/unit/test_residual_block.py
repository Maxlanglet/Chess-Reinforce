import pytest
import torch
from torch import nn

from chess_reinforce.models.residual_block import ResidualBlock, ResNetInitError


def zero_residual(block: ResidualBlock) -> ResidualBlock:
    """With bn2's scale at 0, the residual branch F(x) outputs exactly 0."""
    nn.init.zeros_(block.bn2.weight)
    return block


def test_output_shape_equals_input_shape():
    x = torch.randn(5, 16, 8, 8)
    assert ResidualBlock(16)(x).shape == x.shape


def test_rejects_non_positive_channels():
    with pytest.raises(ResNetInitError):
        ResidualBlock(0)


def test_zero_residual_branch_is_the_identity_plus_relu():
    block = zero_residual(ResidualBlock(16)).eval()
    x = torch.randn(3, 16, 8, 8)
    assert torch.allclose(block(x), torch.relu(x))


def test_gradient_reaches_the_input_through_the_skip_connection():
    block = zero_residual(ResidualBlock(16))
    x = torch.randn(2, 16, 8, 8, requires_grad=True)
    block(x).sum().backward()

    # F(x) contributes nothing, so the whole gradient comes from the skip path: d relu(x) / dx
    assert torch.equal(x.grad, (x > 0).float())
