import chess
import pytest

from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.environment.encoding import (
    _INDEX_TO_KEY,
    index_to_move,
    legal_mask,
    move_to_index,
)

PROMOTION_FEN = "8/4P3/8/8/8/8/k7/7K w - - 0 1"


def random_positions(num_games: int = 30, seed: int = 0):
    agent = RandomAgent(seed)
    for _ in range(num_games):
        board = chess.Board()
        while not board.is_game_over() and len(board.move_stack) < 150:
            yield board.copy()
            board.push(agent.select_action(board))


def test_round_trip_on_random_positions():
    for board in random_positions():
        for move in board.legal_moves:
            assert index_to_move(move_to_index(move, board.turn), board) == move


def test_legal_moves_have_unique_indices():
    for board in random_positions(num_games=10):
        indices = {move_to_index(m, board.turn) for m in board.legal_moves}
        assert len(indices) == board.legal_moves.count()


def test_mask_matches_legal_moves():
    for board in random_positions(num_games=10):
        mask = legal_mask(board)
        assert mask.dtype == bool
        assert mask.sum() == board.legal_moves.count()


def test_mirrored_moves_share_an_index():
    assert move_to_index(chess.Move.from_uci("e2e4"), chess.WHITE) == move_to_index(
        chess.Move.from_uci("e7e5"), chess.BLACK
    )


def test_promotions():
    board = chess.Board(PROMOTION_FEN)
    queen = move_to_index(chess.Move.from_uci("e7e8q"), board.turn)
    rook = move_to_index(chess.Move.from_uci("e7e8r"), board.turn)
    assert queen // 64 < 56      # queen promotion uses a slide type
    assert rook // 64 >= 64      # underpromotion type
    assert index_to_move(queen, board) == chess.Move.from_uci("e7e8q")


def test_black_queen_promotion_round_trip():
    board = chess.Board("7k/8/8/8/8/8/4p3/K7 b - - 0 1")
    move = chess.Move.from_uci("e2e1q")
    assert index_to_move(move_to_index(move, board.turn), board) == move


def test_invalid_slot_raises():
    impossible = next(i for i, key in enumerate(_INDEX_TO_KEY) if key is None)
    with pytest.raises(ValueError):
        index_to_move(impossible, chess.Board())