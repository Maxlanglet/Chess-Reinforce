import chess
import numpy as np
from loguru import logger

NUM_PIECE_TYPES = 6
NUM_PIECE_PLANES = 12  # 6 piece types × 2 sides
# 12–15: my K-side, my Q-side, their K-side, their Q-side
MY_KINGSIDE_PLANE = 12
MY_QUEENSIDE_PLANE = 13
THEIR_KINGSIDE_PLANE = 14
THEIR_QUEENSIDE_PLANE = 15

# En passant plane
EN_PASSANT_PLANE = 16

HALFMOVE_PLANE = 17
REPETITION_PLANE = 18
COLOUR_PLANE = 19
NUM_PLANES = 20
LAST_RANK = 7


# Possible move directions
# (delta_rank, delta_file): N, NE, E, SE, S, SW, W, NW
QUEEN_DIRECTIONS = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
]  # 56 possible slides
KNIGHT_OFFSETS = [
    (2, 1),
    (1, 2),
    (-1, 2),
    (-2, 1),
    (-2, -1),
    (-1, -2),
    (1, -2),
    (2, -1),
]  # 8 possible knight moves
UNDERPROMOTIONS = [chess.KNIGHT, chess.BISHOP, chess.ROOK]
NUM_MOVE_TYPES = 73
NUM_ACTIONS = NUM_MOVE_TYPES * 64  # 4672

# HalfMove scale
HALFMOVE_SCALE = 100.0  # the fifty move rule triggers at 100 half moves

MoveKey = tuple[
    chess.Square, chess.Square, chess.PieceType | None
]  # (from, to, promotion)


def _build_tables() -> tuple[dict[MoveKey, int], list[MoveKey | None]]:
    move_to_index: dict[MoveKey, int] = {}
    index_to_key: list[MoveKey | None] = [None] * NUM_ACTIONS
    for from_square in chess.SQUARES:
        rank = chess.square_rank(from_square)
        file = chess.square_file(from_square)

        # Slides index
        for direction_index, (delta_rank, delta_file) in enumerate(QUEEN_DIRECTIONS):
            for distance in range(1, 8):
                to_rank = rank + delta_rank * distance
                to_file = file + delta_file * distance
                move_type = direction_index * 7 + (distance - 1)
                _register(
                    move_to_index,
                    index_to_key,
                    from_square,
                    to_rank=to_rank,
                    to_file=to_file,
                    promotion=None,
                    move_type=move_type,
                )

        # Knight index
        for knight_index, (delta_rank, delta_file) in enumerate(KNIGHT_OFFSETS):
            move_type = (
                56 + knight_index
            )  # 56 because of the possible moves on a board for normal pieces, this is the offset of the index #  noqa: E501
            to_rank = rank + delta_rank
            to_file = file + delta_file
            _register(
                move_to_index,
                index_to_key,
                from_square,
                to_rank=to_rank,
                to_file=to_file,
                promotion=None,
                move_type=move_type,
            )

        # Underpromotion index
        if rank == 6:
            for pawn_direction_index, delta_file in enumerate((-1, 0, 1)):
                for piece_index, piece in enumerate(UNDERPROMOTIONS):
                    move_type = (
                        64 + pawn_direction_index * 3 + piece_index
                    )  # 3 possible directions of promotion for pawns
                    to_file = file + delta_file
                    to_rank = LAST_RANK  # Always promotes on the 8th rank
                    _register(
                        move_to_index,
                        index_to_key,
                        from_square,
                        to_rank=to_rank,
                        to_file=to_file,
                        promotion=piece,
                        move_type=move_type,
                    )

    return move_to_index, index_to_key


def _register(
    move_to_index: dict[MoveKey, int],
    index_to_key: list[MoveKey | None],
    from_square: chess.Square,
    to_rank: int,
    to_file: int,
    promotion: chess.PieceType | None,
    move_type: int,
) -> None:
    if not (0 <= to_rank < 8 and 0 <= to_file < 8):
        return

    key = (from_square, chess.square(to_file, to_rank), promotion)
    index = move_type * 64 + from_square
    move_to_index[key] = index
    index_to_key[index] = key


_MOVE_TO_INDEX, _INDEX_TO_KEY = _build_tables()


def encode_board(board: chess.Board) -> np.ndarray:

    # Perspective on the correct player (AI will learn to play his color only)
    repeated = board.is_repetition(2)
    is_white_to_move = board.turn == chess.WHITE

    if not is_white_to_move:
        board = (
            board.mirror()
        )  # no move stack present here, swaps colors and flips board

    # Pieces planes
    planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    for piece in chess.PIECE_TYPES:
        for color in chess.COLORS:
            for square in board.pieces(piece, color):
                _set_square(
                    planes[_piece_plane(piece, mine=color == chess.WHITE)], square
                )

    # Castling plane
    planes[MY_KINGSIDE_PLANE] = float(board.has_kingside_castling_rights(chess.WHITE))
    planes[THEIR_KINGSIDE_PLANE] = float(
        board.has_kingside_castling_rights(chess.BLACK)
    )
    planes[MY_QUEENSIDE_PLANE] = float(board.has_queenside_castling_rights(chess.WHITE))
    planes[THEIR_QUEENSIDE_PLANE] = float(
        board.has_queenside_castling_rights(chess.BLACK)
    )

    # En passant
    if board.has_legal_en_passant():
        square = board.ep_square
        _set_square(planes[EN_PASSANT_PLANE], square)

    planes[HALFMOVE_PLANE] = board.halfmove_clock / HALFMOVE_SCALE
    planes[REPETITION_PLANE] = float(repeated)
    planes[COLOUR_PLANE] = float(is_white_to_move)

    logger.info(planes)

    return planes


def move_to_index(move: chess.Move, turn: chess.Color) -> int:
    """Index of ``move`` in the 4672-slot policy, from the mover's perspective."""
    if turn == chess.BLACK:
        move = _mirror_move(move)
    promotion = None if move.promotion == chess.QUEEN else move.promotion
    try:
        return _MOVE_TO_INDEX[(move.from_square, move.to_square, promotion)]
    except KeyError:
        raise ValueError(f"Move {move.uci()} cannot be encoded") from None


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """Decode a policy index into a move for the side to move on ``board``."""
    if not 0 <= index < NUM_ACTIONS or (key := _INDEX_TO_KEY[index]) is None:
        raise ValueError(f"Index {index} is not a valid move slot")

    from_square, to_square, promotion = key
    is_black = board.turn == chess.BLACK
    original_from = chess.square_mirror(from_square) if is_black else from_square

    if (
        promotion is None
        and chess.square_rank(to_square) == LAST_RANK
        and board.piece_type_at(original_from) == chess.PAWN
    ):
        promotion = chess.QUEEN

    move = chess.Move(from_square, to_square, promotion)
    return _mirror_move(move) if is_black else move


def legal_mask(board: chess.Board) -> np.ndarray:
    """Boolean mask of shape (NUM_ACTIONS,), True for every legal move."""
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    for move in board.legal_moves:
        mask[move_to_index(move, board.turn)] = True
    return mask


def _mirror_move(move: chess.Move) -> chess.Move:
    return chess.Move(
        chess.square_mirror(move.from_square),
        chess.square_mirror(move.to_square),
        move.promotion,
    )


def _set_square(plane: np.ndarray, square: chess.Square) -> None:
    plane[chess.square_rank(square), chess.square_file(square)] = 1.0


def _piece_plane(piece_type: chess.PieceType, mine: bool) -> int:
    return piece_type - 1 + (0 if mine else NUM_PIECE_TYPES)
