import math
from dataclasses import dataclass, field

import chess

from chess_reinforce.algorithms.evaluator import Evaluator


@dataclass(slots=True)
class MCTSNode:
    prior: float
    value_sum: float = 0.0
    visit_count: int = 0
    children: dict[chess.Move, "MCTSNode"] = field(default_factory=dict)

    @property
    def is_expanded(self) -> bool:
        return bool(self.children)

    @property
    def q(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class MCTSError(Exception):
    pass


def puct_score(child: MCTSNode, sqrt_parent_visits: float, c_puct: float) -> float:
    exploration = c_puct * child.prior * (sqrt_parent_visits / (1 + child.visit_count))
    return child.q + exploration


def select_child(node: MCTSNode, c_puct: float) -> tuple[chess.Move, MCTSNode]:

    if not node.children:
        raise MCTSError("select_child needs an expanded node")

    sqrt_n = math.sqrt(node.visit_count)
    return max(node.children.items(), key=lambda item: puct_score(item[1], sqrt_n, c_puct))


def terminal_value(board: chess.Board) -> float | None:
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    if outcome.winner is None:
        return 0.0

    return 1.0 if outcome.winner == board.turn else -1.0


def evaluate_leaf(node: MCTSNode, board: chess.Board, evaluator: Evaluator) -> float:  # Side to move's view
    value = terminal_value(board)
    if value is not None:
        return value

    priors, value = evaluator.evaluate(board)
    expand(node, priors)
    return value


def expand(node: MCTSNode, priors: dict[chess.Move, float]) -> None:
    for move, prior in priors.items():
        node.children[move] = MCTSNode(prior=prior)


# TODO: Could optimize by copying the board rather than pushing and popping, beware of the board.copy(stack=False) which loses the move history
def simulate(root: MCTSNode, board: chess.Board, evaluator: Evaluator, c_puct: float) -> None:
    node: MCTSNode = root
    path: list[MCTSNode] = [root]

    pushed = 0
    try:
        while node.is_expanded:
            move, node = select_child(node, c_puct)
            board.push(move)
            pushed += 1
            path.append(node)
        value = evaluate_leaf(node, board, evaluator)
        backup(path, value)
    finally:
        for _ in range(pushed):
            board.pop()


def backup(path: list[MCTSNode], value: float) -> None:

    value = -value  # value is from the leaf's side to move, each node store the view of the player who moved into it
    for node in reversed(path):
        node.visit_count += 1
        node.value_sum += value
        value = -value
