import chess
import pytest
import torch

from chess_reinforce.agents.factory import load_policy_network
from chess_reinforce.agents.policy_agent import PolicyAgent
from chess_reinforce.environment.encoding import NUM_ACTIONS, encode_board, legal_mask
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork, AlphaZeroNetworkError, AZWrongDimensionError
from chess_reinforce.models.policy_network import mask_logits
from chess_reinforce.training.session import create_session, save_checkpoint
from chess_reinforce.training.training_config import PPOConfig

MODEL_NAME = "alpha_zero"
POSITIONS = [
    chess.STARTING_FEN,
    "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "8/5k2/8/3Q4/8/8/2K5/8 b - - 0 1",
]


def small_network() -> AlphaZeroNetwork:
    torch.manual_seed(0)
    return AlphaZeroNetwork(channels=16, num_layers=2)


def batch_of(*fens: str) -> torch.Tensor:
    return torch.stack([torch.from_numpy(encode_board(chess.Board(fen))) for fen in fens])


@pytest.mark.parametrize("batch_size", [1, 4])
def test_output_shapes(batch_size):
    logits, value = small_network().eval()(batch_of(*POSITIONS[:batch_size]))
    assert logits.shape == (batch_size, NUM_ACTIONS)
    assert value.shape == (batch_size,)


def test_value_is_in_tanh_range():
    _, value = small_network().eval()(100 * torch.randn(16, 20, 8, 8))
    assert value.abs().max() <= 1.0


def test_policy_logits_are_the_first_forward_output():
    network = small_network().eval()
    planes = batch_of(*POSITIONS)
    assert torch.equal(network.policy_logits(planes), network(planes)[0])


def test_rejects_unbatched_input():
    with pytest.raises(AZWrongDimensionError):
        small_network()(torch.from_numpy(encode_board(chess.Board())))


def test_rejects_zero_residual_blocks():
    with pytest.raises(AlphaZeroNetworkError):
        AlphaZeroNetwork(num_layers=0)


def test_masked_probabilities_only_cover_legal_moves():
    board = chess.Board(POSITIONS[2])
    mask = torch.from_numpy(legal_mask(board)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(mask_logits(small_network().eval().policy_logits(batch_of(POSITIONS[2])), mask), dim=1)
    assert probs[~mask].sum() == 0
    assert probs[mask].sum() == pytest.approx(1.0)


def test_gradient_reaches_the_stem_through_a_deep_tower():
    network = AlphaZeroNetwork(channels=16, num_layers=8)
    logits, value = network(batch_of(*POSITIONS))
    (logits.sum() + value.sum()).backward()
    stem_conv = network.stem[0]
    assert stem_conv.weight.grad is not None
    assert stem_conv.weight.grad.abs().sum() > 0


# Batch norm: the behaviour that differs between train() and eval()


def test_eval_mode_is_deterministic_and_independent_of_the_batch():
    network = small_network().eval()
    with torch.no_grad():
        alone, _ = network(batch_of(POSITIONS[0]))
        in_batch, _ = network(batch_of(*POSITIONS))
        again, _ = network(batch_of(POSITIONS[0]))
    assert torch.equal(alone, again)
    assert torch.allclose(alone[0], in_batch[0], atol=1e-5)


def test_train_mode_depends_on_the_rest_of_the_batch():
    network = small_network().train()
    with torch.no_grad():
        alone, _ = network(batch_of(POSITIONS[0]))
        in_batch, _ = network(batch_of(*POSITIONS))
    assert not torch.allclose(alone[0], in_batch[0], atol=1e-5)


def test_only_train_mode_updates_running_statistics():
    network = small_network()
    batch_norm = network.stem[1]
    planes = batch_of(*POSITIONS)

    before = batch_norm.running_mean.clone()
    with torch.no_grad():
        network.eval()(planes)
    assert torch.equal(batch_norm.running_mean, before)

    with torch.no_grad():
        network.train()(planes)
    assert not torch.equal(batch_norm.running_mean, before)


# Integration with the rest of the project


def test_policy_agent_plays_a_legal_move():
    board = chess.Board(POSITIONS[2])
    agent = PolicyAgent(small_network().eval(), greedy=False, seed=0)
    assert agent.select_action(board) in board.legal_moves


def test_checkpoint_round_trip_through_the_registry(tmp_path):
    config = PPOConfig(model="alpha_zero", channels=16, num_layers=2, output_dir=tmp_path)
    session = create_session(config, config.model)
    path = save_checkpoint(session, 1)

    loaded = load_policy_network(path, session.device)

    assert isinstance(loaded, AlphaZeroNetwork)
    assert not loaded.training  # loaded checkpoints are ready to play
    planes = batch_of(*POSITIONS).to(session.device)  # the session uses CUDA when it is available
    with torch.no_grad():
        expected, _ = session.network.eval()(planes)
        actual, _ = loaded(planes)
    assert torch.allclose(expected, actual)
