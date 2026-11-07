import chess
import pytest

from chess_reinforce.algorithms.mcts import MCTSError, MCTSNode, select_child


def test_selects_highest_prior_when_all_unvisited() -> None:
    root = MCTSNode(prior=1.0, visit_count=1)
    a, b = chess.Move.from_uci("e2e4"), chess.Move.from_uci("d2d4")
    root.children = {a: MCTSNode(prior=0.3), b: MCTSNode(prior=0.7)}
    move, _ = select_child(root, c_puct=1.5)
    assert move == b


def test_unexpanded_node_raises() -> None:
    with pytest.raises(MCTSError):
        select_child(MCTSNode(prior=1.0, visit_count=3), c_puct=1.5)
