import chess
import pytest
import torch

from chess_reinforce.agents.base import Agent
from chess_reinforce.agents.policy_agent import PolicyAgent
from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.game import play_game
from chess_reinforce.models.policy_network import PolicyNetwork

POSITIONS = [
    chess.STARTING_FEN,
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",   # en passant available
    "7k/8/8/8/8/8/4p3/K7 b - - 0 1",       # black promotion
]


@pytest.fixture
def network() -> PolicyNetwork:
    torch.manual_seed(0)
    return PolicyNetwork()


def test_satisfies_agent_protocol(network):
    assert isinstance(PolicyAgent(network), Agent)


@pytest.mark.parametrize("greedy", [True, False])
@pytest.mark.parametrize("fen", POSITIONS)
def test_returns_legal_move(network, fen, greedy):
    board = chess.Board(fen)
    assert PolicyAgent(network, greedy=greedy, seed=0).select_action(board) in board.legal_moves


def test_does_not_mutate_board(network):
    board = chess.Board()
    PolicyAgent(network, seed=0).select_action(board)
    assert board.fen() == chess.STARTING_FEN and board.move_stack == []


def test_same_seed_same_game(network):
    first = play_game(PolicyAgent(network, seed=5), RandomAgent(5), max_plies=60)
    second = play_game(PolicyAgent(network, seed=5), RandomAgent(5), max_plies=60)
    assert first.moves == second.moves


def test_plays_full_game(network):
    record = play_game(PolicyAgent(network, seed=0), RandomAgent(0), max_plies=150)
    assert 0 < record.num_plies <= 150