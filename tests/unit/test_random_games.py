import chess
import pytest

from chess_reinforce.agents.base import Agent
from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.environment.chess_env import ChessEnvironment


def play_game(white: Agent, black: Agent, max_plies: int = 300):
    env = ChessEnvironment(max_plies=max_plies)
    board = env.reset()
    agents = {chess.WHITE: white, chess.BLACK: black}
    moves = []
    while not env.is_over:
        move = agents[board.turn].select_action(board)
        board = env.step(move).observation
        moves.append(move)
    return env, moves


@pytest.mark.parametrize("seed", range(20))
def test_random_games_finish_cleanly(seed):
    env, moves = play_game(RandomAgent(seed), RandomAgent(seed + 1000))
    assert env.is_over
    assert env.is_terminated != env.is_truncated
    assert 0 < len(moves) <= 300


def test_games_are_reproducible():
    _, first = play_game(RandomAgent(42), RandomAgent(43))
    _, second = play_game(RandomAgent(42), RandomAgent(43))
    assert first == second


def test_different_seeds_give_different_games():
    _, first = play_game(RandomAgent(0), RandomAgent(1))
    _, second = play_game(RandomAgent(2), RandomAgent(3))
    assert first != second