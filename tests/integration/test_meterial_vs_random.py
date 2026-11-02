import pytest

from chess_reinforce.agents.material_agent import MaterialAgent
from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.game import play_game


@pytest.mark.parametrize("seed", range(10))
def test_material_never_loses_as_white(seed):
    record = play_game(MaterialAgent(seed=seed), RandomAgent(seed), max_plies=200)
    assert record.result != "0-1"


@pytest.mark.parametrize("seed", range(10))
def test_material_never_loses_as_black(seed):
    record = play_game(RandomAgent(seed), MaterialAgent(seed=seed), max_plies=200)
    assert record.result != "1-0"
