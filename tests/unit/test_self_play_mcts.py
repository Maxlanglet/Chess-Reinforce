import chess
import numpy as np
import pytest

from chess_reinforce.algorithms.evaluator import UniformEvaluator
from chess_reinforce.algorithms.mcts import MCTS
from chess_reinforce.algorithms.mcts_config import MCTSConfig
from chess_reinforce.algorithms.reinforce import outcome_for_agent
from chess_reinforce.environment.encoding import NUM_ACTIONS, encode_board, legal_mask
from chess_reinforce.training.self_play_mcts import play_self_play_game, play_self_play_games

WHITE_MATES_IN_ONE = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
BLACK_MATES_IN_ONE = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2"


def make_mcts(simulations: int = 200, seed: int = 0) -> MCTS:
    return MCTS(UniformEvaluator(), MCTSConfig(num_simulations=simulations, dirichlet_epsilon=0.0), seed=seed)


@pytest.mark.parametrize(("fen", "result"), [(WHITE_MATES_IN_ONE, "1-0"), (BLACK_MATES_IN_ONE, "0-1")])
def test_the_side_that_mates_gets_plus_one(fen: str, result: str) -> None:
    game = play_self_play_game(make_mcts(), max_plies=10, sampling_plies=0, start_fen=fen)

    assert game.record.result == result
    assert [sample.z for sample in game.samples] == [1.0]


def test_z_alternates_with_the_side_to_move() -> None:
    game = play_self_play_game(make_mcts(simulations=16), max_plies=40, sampling_plies=40)
    board = game.record.initial_board()
    white_z = outcome_for_agent(game.record, chess.WHITE)

    for move, sample in zip(game.record.moves, game.samples, strict=True):
        assert sample.z == (white_z if board.turn == chess.WHITE else -white_z)
        board.push(move)


def test_truncated_game_has_zero_targets() -> None:
    game = play_self_play_game(make_mcts(simulations=8), max_plies=4)

    assert game.record.truncated
    assert len(game.samples) == game.record.num_plies == 4
    assert all(sample.z == 0.0 for sample in game.samples)


def test_batched_games_match_games_played_one_by_one() -> None:
    def config_mcts(seed: int) -> MCTS:
        return MCTS(UniformEvaluator(), MCTSConfig(num_simulations=8), seed=seed)

    alone = [play_self_play_game(config_mcts(seed), max_plies=20, sampling_plies=20) for seed in range(4)]
    batched = play_self_play_games([config_mcts(seed) for seed in range(4)], UniformEvaluator(), max_plies=20, sampling_plies=20)

    assert [game.record for game in batched] == [game.record for game in alone]
    for game_batched, game_alone in zip(batched, alone, strict=True):
        for a, b in zip(game_batched.samples, game_alone.samples, strict=True):
            assert (a.planes == b.planes).all() and (a.legal_indices == b.legal_indices).all() and (a.legal_pi == b.legal_pi).all() and a.z == b.z


def test_samples_describe_the_position_before_each_move() -> None:
    game = play_self_play_game(make_mcts(simulations=16), max_plies=12)
    board = game.record.initial_board()

    for move, sample in zip(game.record.moves, game.samples, strict=True):
        recorded = np.zeros(NUM_ACTIONS, dtype=bool)
        recorded[sample.legal_indices] = True
        assert (sample.planes == encode_board(board)).all()
        assert (recorded == legal_mask(board)).all()
        assert sample.pi.sum() == pytest.approx(1.0)
        board.push(move)
