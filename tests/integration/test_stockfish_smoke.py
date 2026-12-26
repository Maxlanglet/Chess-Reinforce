import shutil

import chess
import chess.engine
import pytest

from chess_reinforce.config import get_settings

STOCKFISH = shutil.which(get_settings().stockfish_path)

pytestmark = pytest.mark.skipif(STOCKFISH is None, reason="Stockfish binary not found (set CHESS_STOCKFISH_PATH)")


def test_stockfish_plays_a_legal_move_at_limited_strength():
    board = chess.Board()
    with chess.engine.SimpleEngine.popen_uci(STOCKFISH) as engine:
        elo = engine.options["UCI_Elo"].min
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
        result = engine.play(board, chess.engine.Limit(time=0.05))
    assert result.move in board.legal_moves
