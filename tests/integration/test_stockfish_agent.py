import os
import shutil
import signal

import chess
import chess.engine
import pytest

from chess_reinforce.agents.base import Agent
from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.agents.stockfish_agent import StockfishAgent
from chess_reinforce.config import get_settings
from chess_reinforce.evaluation.match import play_match

pytestmark = pytest.mark.skipif(shutil.which(get_settings().stockfish_path) is None, reason="Stockfish binary not found (set CHESS_STOCKFISH_PATH)")

FAST = 0.01  # seconds per move: correctness only, the ladder's fixed time is for calibration
ONE_LEGAL_MOVE_FEN = "7k/8/8/8/8/8/8/K5R1 b - - 0 1"
EXIT_TIMEOUT = 5


@pytest.fixture
def agent():
    with StockfishAgent(elo=1320, time_limit=FAST) as stockfish:
        yield stockfish


def test_satisfies_agent_protocol(agent):
    assert isinstance(agent, Agent)


def test_returns_legal_move_from_start(agent):
    board = chess.Board()
    assert board.is_legal(agent.select_action(board))


def test_returns_the_only_legal_move(agent):
    assert agent.select_action(chess.Board(ONE_LEGAL_MOVE_FEN)) == chess.Move.from_uci("h8h7")


def test_does_not_mutate_board_with_history(agent):
    board = chess.Board()
    for uci in ["e2e4", "e7e5", "g1f3"]:
        board.push_uci(uci)
    fen, stack = board.fen(), list(board.move_stack)
    agent.select_action(board)
    assert board.fen() == fen
    assert board.move_stack == stack


def test_plays_a_match_through_play_match(agent):
    result, _ = play_match(agent, RandomAgent(0), num_pairs=1, max_plies=40)
    assert result.games == 2


def test_engine_is_closed_after_an_exception_in_with():
    with pytest.raises(RuntimeError, match="boom"), StockfishAgent(elo=1320, time_limit=FAST) as stockfish:
        raise RuntimeError("boom")
    stockfish._engine.returncode.result(timeout=EXIT_TIMEOUT)
    with pytest.raises(chess.engine.EngineTerminatedError):
        stockfish.select_action(chess.Board())


def test_close_survives_a_killed_engine():
    stockfish = StockfishAgent(elo=1320, time_limit=FAST)
    os.kill(stockfish._engine.transport.get_pid(), signal.SIGKILL)
    stockfish._engine.returncode.result(timeout=EXIT_TIMEOUT)
    stockfish.close()
    stockfish.close()


def test_invalid_elo_raises_and_closes_the_engine(monkeypatch):
    started: list[chess.engine.SimpleEngine] = []
    popen_uci = chess.engine.SimpleEngine.popen_uci

    def recording_popen_uci(*args, **kwargs):
        started.append(popen_uci(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", recording_popen_uci)
    with pytest.raises(ValueError, match="UCI_Elo"):
        StockfishAgent(elo=100_000, time_limit=FAST)
    assert len(started) == 1
    started[0].returncode.result(timeout=EXIT_TIMEOUT)
