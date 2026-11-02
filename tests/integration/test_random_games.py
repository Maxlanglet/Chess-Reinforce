import pytest

from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.game import play_game


@pytest.mark.parametrize("seed", range(20))
def test_random_games_finish_cleanly(seed):
    record = play_game(RandomAgent(seed), RandomAgent(seed + 1000))
    assert (record.outcome is None) == record.truncated
    assert 0 < record.num_plies <= 300
    assert record.result in {"1-0", "0-1", "1/2-1/2", "*"}


def test_games_are_reproducible():
    first = play_game(RandomAgent(42), RandomAgent(43))
    second = play_game(RandomAgent(42), RandomAgent(43))
    assert first.moves == second.moves


def test_different_seeds_give_different_games():
    first = play_game(RandomAgent(0), RandomAgent(1))
    second = play_game(RandomAgent(2), RandomAgent(3))
    assert first.moves != second.moves
