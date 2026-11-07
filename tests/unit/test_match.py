import random

import chess

from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.algorithms.reinforce import agent_positions
from chess_reinforce.evaluation.match import board_after, play_match, random_openings


def test_random_opening_is_playable_and_reproducible():
    for seed in range(50):
        opening = random_openings(random.Random(seed), plies=6)
        assert not board_after(opening).is_game_over(claim_draw=True)
        assert opening == random_openings(random.Random(seed), plies=6)


def test_pair_shares_one_opening_and_records_it():
    _, games = play_match(RandomAgent(0), RandomAgent(1), num_pairs=2, max_plies=20, opening_plies=4, seed=0)
    fens = [game.record.start_fen for game in games]
    assert fens[0] == fens[1] and fens[2] == fens[3]
    assert fens[0] != fens[2]


def test_stored_opening_leads_to_the_start_position():
    _, games = play_match(RandomAgent(0), RandomAgent(1), num_pairs=2, max_plies=20, opening_plies=4, seed=0)
    for game in games:
        assert len(game.opening) == 4
        assert board_after(game.opening).fen() == game.record.start_fen


def test_agent_positions_replays_from_start_fen():
    _, games = play_match(RandomAgent(0), RandomAgent(1), num_pairs=1, max_plies=20, opening_plies=3, seed=0)
    record = games[0].record
    white_states, _, _ = agent_positions(record, chess.WHITE)
    black_states, _, _ = agent_positions(record, chess.BLACK)
    assert len(white_states) + len(black_states) == record.num_plies
