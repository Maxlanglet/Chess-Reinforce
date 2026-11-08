import chess
import pytest
import torch

from chess_reinforce.algorithms.evaluator import GameOverEvaluatorError, NetworkEvaluator, TrainingEvaluatorError
from chess_reinforce.algorithms.mcts import MCTSNode, simulate
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork


@pytest.fixture
def network() -> AlphaZeroNetwork:
    torch.manual_seed(0)
    return AlphaZeroNetwork(channels=16, num_layers=1).eval()


def test_priors_cover_exactly_the_legal_moves(network: AlphaZeroNetwork) -> None:
    board = chess.Board()
    priors, value = NetworkEvaluator(network).evaluate(board)

    assert set(priors) == set(board.legal_moves)
    assert sum(priors.values()) == pytest.approx(1.0, abs=1e-5)
    assert all(p >= 0 for p in priors.values())
    assert -1.0 <= value <= 1.0


def test_training_mode_raises(network: AlphaZeroNetwork) -> None:
    network.train()
    with pytest.raises(TrainingEvaluatorError):
        NetworkEvaluator(network).evaluate(chess.Board())


def test_finished_game_raises(network: AlphaZeroNetwork) -> None:
    board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")  # fool's mate
    with pytest.raises(GameOverEvaluatorError):
        NetworkEvaluator(network).evaluate(board)


def test_evaluate_does_not_change_batch_norm_statistics(network: AlphaZeroNetwork) -> None:
    before = network.stem[1].running_mean.clone()
    NetworkEvaluator(network).evaluate(chess.Board())
    assert torch.equal(network.stem[1].running_mean, before)


class UniformEvaluator:
    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        moves = list(board.legal_moves)
        return {move: 1 / len(moves) for move in moves}, 0.0


class FailingEvaluator:
    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        raise AssertionError("terminal positions must not be evaluated")


@pytest.mark.parametrize(
    ("fen", "mate"),
    [
        ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"),
        ("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2", "d8h4"),
    ],
)
def test_finds_mate_in_one(fen: str, mate: str) -> None:
    board = chess.Board(fen)
    root = MCTSNode(prior=1.0)
    for _ in range(200):
        simulate(root, board, UniformEvaluator(), c_puct=1.5)
    best = max(root.children, key=lambda move: root.children[move].visit_count)
    assert best == chess.Move.from_uci(mate)
