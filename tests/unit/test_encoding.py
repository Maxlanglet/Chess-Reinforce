import chess
import numpy as np
import pytest

from chess_reinforce.environment.encoding import (
    _INDEX_TO_KEY,
    _MOVE_TO_INDEX,
    COLOUR_PLANE,
    EN_PASSANT_PLANE,
    HALFMOVE_PLANE,
    MY_KINGSIDE_PLANE,
    NUM_ACTIONS,
    NUM_PLANES,
    REPETITION_PLANE,
    THEIR_KINGSIDE_PLANE,
    encode_board,
)

WHITE_EP = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"
BLACK_EP = "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1"


# --- Board encoding ---------------------------------------------------------

def test_shape_and_dtype():
    planes = encode_board(chess.Board())
    assert planes.shape == (NUM_PLANES, 8, 8)
    assert planes.dtype == np.float32


def test_my_pawns_on_second_rank_at_start():
    expected = np.zeros((8, 8), dtype=np.float32)
    expected[1, :] = 1.0
    np.testing.assert_array_equal(encode_board(chess.Board())[0], expected)


def test_32_pieces_at_start():
    assert encode_board(chess.Board())[:12].sum() == 32


def test_black_to_move_is_mirror_of_white():
    board = chess.Board()
    board.push_uci("e2e4")
    np.testing.assert_array_equal(
        encode_board(board)[:COLOUR_PLANE],
        encode_board(board.mirror())[:COLOUR_PLANE],
    )


def test_colour_plane():
    board = chess.Board()
    assert encode_board(board)[COLOUR_PLANE].min() == 1.0
    board.push_uci("e2e4")
    assert encode_board(board)[COLOUR_PLANE].max() == 0.0


def test_halfmove_plane_is_scaled():
    board = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 50 80")
    np.testing.assert_allclose(encode_board(board)[HALFMOVE_PLANE], 0.5)


def test_repetition_plane():
    board = chess.Board()
    assert encode_board(board)[REPETITION_PLANE].max() == 0.0
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        board.push_uci(uci)
    assert encode_board(board)[REPETITION_PLANE].min() == 1.0


def test_castling_planes_follow_perspective():
    board = chess.Board("r3k2r/p7/8/8/8/8/P7/R3K2R w KQkq - 0 1")
    board.push_uci("e1e2")  # White's king moves: White loses both rights
    planes = encode_board(board)  # Black to move
    assert planes[MY_KINGSIDE_PLANE].min() == 1.0
    assert planes[THEIR_KINGSIDE_PLANE].max() == 0.0

    board.push_uci("a7a6")
    planes = encode_board(board)  # White to move
    assert planes[MY_KINGSIDE_PLANE].max() == 0.0
    assert planes[THEIR_KINGSIDE_PLANE].min() == 1.0


def test_does_not_mutate_board():
    board = chess.Board()
    board.push_uci("e2e4")
    fen, stack = board.fen(), list(board.move_stack)
    encode_board(board)
    assert board.fen() == fen and board.move_stack == stack


@pytest.mark.parametrize("fen", [WHITE_EP, BLACK_EP])
def test_en_passant_marks_single_target_square(fen):
    plane = encode_board(chess.Board(fen))[EN_PASSANT_PLANE]
    assert plane.sum() == 1
    assert plane[5, 3] == 1.0


def test_no_en_passant_plane_when_capture_impossible():
    board = chess.Board()
    board.push_uci("e2e4")
    assert encode_board(board)[EN_PASSANT_PLANE].sum() == 0


# --- Move tables ------------------------------------------------------------

def test_action_space_size():
    assert NUM_ACTIONS == 4672
    assert len(_INDEX_TO_KEY) == NUM_ACTIONS


def test_number_of_reachable_slots():
    assert len(_MOVE_TO_INDEX) == 1858
    assert sum(key is not None for key in _INDEX_TO_KEY) == 1858


def test_tables_are_inverse():
    for key, index in _MOVE_TO_INDEX.items():
        assert _INDEX_TO_KEY[index] == key


@pytest.mark.parametrize(
    ("key", "index"),
    [
        ((chess.E2, chess.E4, None), 76),            # slide: north by 2
        ((chess.G1, chess.F3, None), 4038),          # knight: offset (2, -1)
        ((chess.E7, chess.E8, chess.ROOK), 4468),    # underpromotion: straight, rook
        ((chess.E7, chess.E8, chess.KNIGHT), 4340),  # underpromotion: straight, knight
    ],
)
def test_known_indices(key, index):
    assert _MOVE_TO_INDEX[key] == index


def test_no_queen_promotion_keys():
    assert all(promotion != chess.QUEEN for _, _, promotion in _MOVE_TO_INDEX)