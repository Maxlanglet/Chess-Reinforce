import random

import chess


class RandomAgent:
    "Plays a uniformly random legal move; seeded for reproducibility."

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def select_action(self, board: chess.Board) -> chess.Move:
        return self._rng.choice(list(board.legal_moves))
