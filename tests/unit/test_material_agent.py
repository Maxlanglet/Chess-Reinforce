import chess
import pytest

from chess_reinforce.agents.base import Agent
from chess_reinforce.agents.material_agent import MaterialAgent, material_balance

FREE_QUEEN_WHITE = "4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1"
FREE_QUEEN_BLACK = "3qk3/8/8/8/3Q4/8/8/4K3 b - - 0 1"
DEFENDED_PAWN = "4k3/8/3p4/4p3/3Q4/8/8/4K3 w - - 0 1"
MATE_IN_ONE = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"
WHITE_QUEEN_UP = "4k3/8/8/8/8/8/8/3QK3 w - - 0 1"


def best_move(fen: str, max_depth: int = 2, seed: int = 0) -> chess.Move:
    return MaterialAgent(max_depth=max_depth, seed=seed).select_action(chess.Board(fen))


def test_satisfies_agent_protocol():
    assert isinstance(MaterialAgent(), Agent)


def test_material_balance_is_zero_at_start():
    assert material_balance(chess.Board(), chess.WHITE) == 0


def test_material_balance_is_symmetric():
    board = chess.Board(WHITE_QUEEN_UP)
    assert material_balance(board, chess.WHITE) == 9
    assert material_balance(board, chess.BLACK) == -9


def test_returns_a_move():
    assert isinstance(best_move(chess.STARTING_FEN), chess.Move)


def test_takes_free_queen_as_white():
    assert best_move(FREE_QUEEN_WHITE) == chess.Move.from_uci("d1d5")


def test_takes_free_queen_as_black():
    assert best_move(FREE_QUEEN_BLACK) == chess.Move.from_uci("d8d4")


def test_depth_two_avoids_defended_pawn():
    assert best_move(DEFENDED_PAWN, max_depth=2) == chess.Move.from_uci("d4d6")


def test_depth_one_falls_for_defended_pawn():
    assert best_move(DEFENDED_PAWN, max_depth=1) == chess.Move.from_uci("d4e5")


@pytest.mark.parametrize("max_depth", [1, 2])
def test_prefers_checkmate_over_material(max_depth):
    assert best_move(MATE_IN_ONE, max_depth=max_depth) == chess.Move.from_uci("a1a8")


def test_does_not_mutate_board():
    board = chess.Board(DEFENDED_PAWN)
    MaterialAgent(seed=0).select_action(board)
    assert board.fen() == DEFENDED_PAWN
    assert board.move_stack == []


def test_same_seed_same_move():
    assert best_move(chess.STARTING_FEN, seed=7) == best_move(chess.STARTING_FEN, seed=7)


def test_ties_are_broken_randomly():
    moves = {best_move(chess.STARTING_FEN, seed=seed) for seed in range(20)}
    assert len(moves) > 1


@pytest.mark.parametrize("max_depth", [0, -1])
def test_invalid_depth_raises(max_depth):
    with pytest.raises(ValueError):
        MaterialAgent(max_depth=max_depth)
