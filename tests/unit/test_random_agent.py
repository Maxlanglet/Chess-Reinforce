import chess
import pytest

from chess_reinforce.agents.base import Agent
from chess_reinforce.agents.random_agent import RandomAgent

ONE_LEGAL_MOVE_FEN = "7k/8/8/8/8/8/8/K5R1 b - - 0 1"


def test_satisfies_agent_protocol():
    assert isinstance(RandomAgent(), Agent)


def test_returns_legal_move_from_start():
    board = chess.Board()
    move = RandomAgent(seed=0).select_action(board)
    assert board.is_legal(move)


def test_returns_the_only_legal_move():
    board = chess.Board(ONE_LEGAL_MOVE_FEN)
    assert RandomAgent(seed=0).select_action(board) == chess.Move.from_uci("h8h7")


def test_does_not_mutate_board():
    board = chess.Board()
    RandomAgent(seed=0).select_action(board)
    assert board.fen() == chess.STARTING_FEN
    assert board.move_stack == []


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_same_seed_same_moves(seed):
    board = chess.Board()
    first = [RandomAgent(seed).select_action(board) for _ in range(1)]
    a, b = RandomAgent(seed), RandomAgent(seed)
    for _ in range(40):
        if board.is_game_over():
            break
        move_a, move_b = a.select_action(board), b.select_action(board)
        assert move_a == move_b
        board.push(move_a)
    assert first
