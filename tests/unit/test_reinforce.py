import chess
import pytest
import torch

from chess_reinforce.agents.material_agent import MaterialAgent
from chess_reinforce.algorithms.reinforce import (
    agent_positions,
    compute_returns,
    normalize_advantages,
    outcome_for_agent,
    reinforce_loss,
)
from chess_reinforce.environment.encoding import (
    encode_board,
    index_to_move,
    legal_mask,
    move_to_index,
)
from chess_reinforce.game import play_game
from chess_reinforce.models.policy_network import PolicyNetwork, mask_logits

MATE_IN_ONE = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"


def test_outcome_for_agent_win_and_loss():
    record = play_game(MaterialAgent(seed=0), MaterialAgent(seed=0), start_fen=MATE_IN_ONE)
    assert outcome_for_agent(record, chess.WHITE) == 1.0
    assert outcome_for_agent(record, chess.BLACK) == -1.0


def test_outcome_for_truncated_game_is_zero():
    record = play_game(MaterialAgent(seed=0), MaterialAgent(seed=1), max_plies=4)
    assert outcome_for_agent(record, chess.WHITE) == 0.0


def test_compute_returns_discounts_towards_start():
    assert compute_returns(3, 1.0, 0.99) == pytest.approx([0.9801, 0.99, 1.0])


@pytest.mark.parametrize(("outcome", "gamma", "expected"), [(-1.0, 1.0, [-1.0] * 4), (0.0, 0.9, [0.0] * 4)])
def test_compute_returns_edge_cases(outcome, gamma, expected):
    assert compute_returns(4, outcome, gamma) == pytest.approx(expected)


def test_compute_returns_empty():
    assert compute_returns(0, 1.0) == []


@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_agent_positions_match_played_moves(color):
    record = play_game(MaterialAgent(seed=0), MaterialAgent(seed=1), max_plies=10)
    states, masks, actions = agent_positions(record, color)
    assert states.shape == (5, 20, 8, 8)
    assert masks.shape == (5, 4672)
    assert actions.dtype.name == "int64"

    board, agent_moves = chess.Board(), []
    for move in record.moves:
        if board.turn == color:
            agent_moves.append((board.copy(), move))
        board.push(move)
    for (position, move), action in zip(agent_moves, actions, strict=True):
        assert index_to_move(int(action), position) == move


def test_normalize_advantages():
    advantages = normalize_advantages(torch.tensor([1.0, 0.0, -1.0, 0.0]))
    assert advantages.mean().item() == pytest.approx(0.0, abs=1e-6)
    assert advantages.std().item() == pytest.approx(1.0, abs=1e-4)


def test_normalize_single_value_is_not_nan():
    assert not torch.isnan(normalize_advantages(torch.tensor([1.0]))).any()


@pytest.mark.parametrize(("advantage", "should_increase"), [(1.0, True), (-1.0, False)])
def test_loss_moves_probability_in_right_direction(advantage, should_increase):
    torch.manual_seed(0)
    network = PolicyNetwork()
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    board = chess.Board()
    states = torch.from_numpy(encode_board(board)).unsqueeze(0)
    masks = torch.from_numpy(legal_mask(board)).unsqueeze(0)
    actions = torch.tensor([move_to_index(chess.Move.from_uci("e2e4"), chess.WHITE)])

    def probability() -> float:
        with torch.no_grad():
            return torch.softmax(mask_logits(network(states), masks), dim=1)[0, actions].item()

    before = probability()
    loss, _ = reinforce_loss(network, states, masks, actions, torch.tensor([advantage]), 0.0)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert (probability() > before) == should_increase
