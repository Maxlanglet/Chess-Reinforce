import chess
import torch
from chess_reinforce.environment.encoding import encode_board
from chess_reinforce.models.policy_network import PolicyNetwork, WrongDimensionError
import pytest
from chess_reinforce.environment.encoding import NUM_ACTIONS, encode_board, legal_mask
from chess_reinforce.models.policy_network import PolicyNetwork, mask_logits, PolicyNetworkError

def test_network_size():
    board = chess.Board()
    encoding = encode_board(board)
    
    tensor = torch.from_numpy(encoding)
    tensor = tensor.unsqueeze(0) # turns (20, 8, 8) into (1, 20, 8, 8) for batch dimension
    model = PolicyNetwork()
    result = model(tensor)
    assert result.size() == (1, 4672)

def batch_of(*boards: chess.Board) -> torch.Tensor:
    return torch.stack([torch.from_numpy(encode_board(b)) for b in boards])

def test_output_shape():
    boards = [chess.Board(), chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 0 1")]
    assert PolicyNetwork()(batch_of(*boards)).shape == (2, NUM_ACTIONS)

def test_rejects_unbatched_input():
    with pytest.raises(WrongDimensionError):
        PolicyNetwork()(torch.from_numpy(encode_board(chess.Board())))

def test_masked_probabilities():
    board = chess.Board()
    mask = torch.from_numpy(legal_mask(board)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(mask_logits(PolicyNetwork()(batch_of(board)), mask), dim=1)
    
    assert probs[~mask].sum() == 0
    assert probs[mask].sum() == pytest.approx(1.0)

def test_invalid_num_layers():
    with pytest.raises(PolicyNetworkError):
        PolicyNetwork(num_layers=0)