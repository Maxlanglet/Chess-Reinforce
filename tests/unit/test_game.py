import chess

from chess_reinforce.agents.material_agent import MaterialAgent
from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.game import GameRecord, play_game

MATE_IN_ONE = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"


def test_record_from_checkmate():
    record = play_game(MaterialAgent(seed=0), MaterialAgent(seed=0), start_fen=MATE_IN_ONE)
    assert record.result == "1-0"
    assert record.num_plies == 1
    assert record.moves == (chess.Move.from_uci("a1a8"),)
    assert not record.truncated
    assert record.outcome.termination == chess.Termination.CHECKMATE


def test_truncated_game_is_unfinished():
    record = play_game(RandomAgent(0), RandomAgent(1), max_plies=1)
    assert record.truncated
    assert record.outcome is None
    assert record.result == "*"
    assert record.num_plies == 1


def test_record_is_immutable():
    record = GameRecord(moves=(), outcome=None, truncated=True)
    try:
        record.truncated = False
    except AttributeError:
        return
    raise AssertionError("GameRecord should be frozen")
