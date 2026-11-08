import math
from dataclasses import dataclass, field

import chess
import numpy as np

from chess_reinforce.algorithms.evaluator import Evaluator
from chess_reinforce.algorithms.mcts_config import MCTSConfig
from chess_reinforce.environment.encoding import move_to_index


@dataclass(slots=True)
class MCTSNode:
    """W and Q are stored from the point of view of the player who moved into this node"""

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


def terminal_value(board: chess.Board, draw_value: float = 0.0) -> float | None:
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    if outcome.winner is None:
        return draw_value

    return 1.0 if outcome.winner == board.turn else -1.0


def draw_value_for(board: chess.Board, root_color: chess.Color, contempt: float) -> float:
    """The root player dislikes draws (-contempt) and assumes its opponent welcomes them (+contempt): still zero-sum."""
    return -contempt if board.turn == root_color else contempt


def evaluate_leaf(node: MCTSNode, board: chess.Board, evaluator: Evaluator, draw_value: float = 0.0) -> float:  # Side to move's view
    value = terminal_value(board, draw_value)
    if value is not None:
        return value

    priors, value = evaluator.evaluate(board)
    expand(node, priors)
    return value


def expand(node: MCTSNode, priors: dict[chess.Move, float]) -> None:
    for move, prior in priors.items():
        node.children[move] = MCTSNode(prior=prior)


# TODO: Could optimize by copying the board rather than pushing and popping, beware of the board.copy(stack=False) which loses the move history
def simulate(root: MCTSNode, board: chess.Board, evaluator: Evaluator, c_puct: float, contempt: float = 0.0) -> None:
    node: MCTSNode = root
    path: list[MCTSNode] = [root]
    root_color = board.turn

    pushed = 0
    try:
        while node.is_expanded:
            move, node = select_child(node, c_puct)
            board.push(move)
            pushed += 1
            path.append(node)
        value = evaluate_leaf(node, board, evaluator, draw_value_for(board, root_color, contempt))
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


def add_dirichlet_noise(root: MCTSNode, alpha: float, epsilon: float, rng: np.random.Generator) -> None:
    noise = rng.dirichlet([alpha] * len(root.children))

    for child, eta in zip(root.children.values(), noise, strict=True):
        child.prior = ((1 - epsilon) * child.prior) + epsilon * eta


def _check_has_visits(root: MCTSNode) -> None:
    if not any(child.visit_count for child in root.children.values()):
        raise MCTSError("The root has no visited children, run a search with num_simulations >= 2 first")


class MCTS:
    def __init__(self, evaluator: Evaluator, config: MCTSConfig, seed: int | None = None) -> None:
        self._evaluator = evaluator
        self._config = config
        self._rng = np.random.default_rng(seed)

    def search(self, board: chess.Board, add_noise: bool = False) -> MCTSNode:
        if terminal_value(board) is not None:
            raise MCTSError(f"Game is over, can't search the tree. FEN: {board.fen()}")

        board = board.copy()
        root = MCTSNode(prior=1.0)

        # First simulation adding dirichlet noise to expand the root, shouldn't be used in eval
        value = evaluate_leaf(root, board, self._evaluator)
        backup([root], value)
        if add_noise:
            add_dirichlet_noise(root, self._config.dirichlet_alpha, self._config.dirichlet_epsilon, self._rng)

        # simulation 2 to N
        for _ in range(self._config.num_simulations - 1):
            simulate(root, board, self._evaluator, self._config.c_puct, self._config.draw_contempt)

        return root

    def policy_target(self, root: MCTSNode, board: chess.Board) -> tuple[np.ndarray, np.ndarray]:
        _check_has_visits(root)
        indices = np.array([move_to_index(move, board.turn) for move in root.children], dtype=np.int16)
        visits = np.array([child.visit_count for child in root.children.values()], dtype=np.float32)

        return indices, visits / visits.sum()

    def select_move(self, root: MCTSNode, temperature: float) -> chess.Move:
        _check_has_visits(root)
        if temperature < 0:
            raise MCTSError(f"Temperature must be >= 0, got {temperature}")

        if temperature == 0:
            return max(root.children, key=lambda move: root.children[move].visit_count)

        moves = list(root.children)
        counts = np.array([child.visit_count for child in root.children.values()], dtype=np.float64)
        probs = (counts / counts.max()) ** (1 / temperature)
        probs /= probs.sum()
        index = self._rng.choice(len(moves), p=probs)
        return moves[index]

    def root_value(self, root: MCTSNode) -> float:
        return -root.q
