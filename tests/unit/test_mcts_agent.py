import random

import chess
import pytest

from chess_reinforce.agents.base import Agent
from chess_reinforce.agents.mcts_agent import MCTSAgent
from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.algorithms.evaluator import UniformEvaluator
from chess_reinforce.algorithms.mcts_config import MCTSConfig
from chess_reinforce.game import play_game


def make_agent(simulations: int = 8, seed: int = 0) -> MCTSAgent:
    return MCTSAgent(UniformEvaluator(), MCTSConfig(num_simulations=simulations), seed=seed)


def random_positions(count: int, seed: int = 0) -> list[chess.Board]:
    rng = random.Random(seed)
    positions = []
    while len(positions) < count:
        board = chess.Board()
        for _ in range(rng.randrange(1, 60)):
            if board.is_game_over(claim_draw=True):
                break
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over(claim_draw=True):
            positions.append(board)
    return positions


def test_implements_the_agent_protocol() -> None:
    assert isinstance(make_agent(), Agent)


def test_only_plays_legal_moves_and_leaves_the_board_unchanged() -> None:
    agent = make_agent()
    for board in random_positions(30):
        fen = board.fen()
        assert agent.select_action(board) in board.legal_moves
        assert board.fen() == fen


@pytest.mark.parametrize(
    ("fen", "mate"),
    [
        ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"),
        ("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2", "d8h4"),
    ],
)
def test_plays_mate_in_one(fen: str, mate: str) -> None:
    assert make_agent(simulations=200).select_action(chess.Board(fen)) == chess.Move.from_uci(mate)


def test_same_seed_gives_the_same_game() -> None:
    first = play_game(make_agent(seed=3), RandomAgent(1), max_plies=20)
    second = play_game(make_agent(seed=3), RandomAgent(1), max_plies=20)
    assert first.moves == second.moves
