import random

import chess

MAX_DEPTH = 2
CHECKMATE = 1000
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def material_balance(board: chess.Board, color: chess.Color) -> int:
    return sum(
        value * (len(board.pieces(piece, color)) - len(board.pieces(piece, not color)))
        for piece, value in PIECE_VALUES.items()
    )


class MaterialAgent:
    def __init__(self, max_depth: int = MAX_DEPTH, seed: int | None = None) -> None:
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}")
        self._max_depth = max_depth
        self._rng = random.Random(seed)

    def select_action(self, board: chess.Board) -> chess.Move:
        scores: dict[chess.Move, int] = {}
        for move in board.legal_moves:
            board.push(move)
            scores[move] = -self._search(board, self._max_depth - 1)
            board.pop()

        best = max(scores.values())

        return self._rng.choice(
            [move for move, score in scores.items() if score == best]
        )

    def _search(self, board: chess.Board, depth: int = MAX_DEPTH) -> int:
        if board.is_checkmate():
            return -CHECKMATE

        if depth == 0 or board.is_game_over():
            return material_balance(board, board.turn)

        best = -CHECKMATE
        for move in board.legal_moves:
            board.push(move)
            best = max(best, -self._search(board, depth - 1))
            board.pop()

        return best
