import math
from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass, field

import chess
import numpy as np

from chess_reinforce.algorithms.evaluator import Evaluation, Evaluator
from chess_reinforce.algorithms.mcts_config import MCTSConfig
from chess_reinforce.environment.encoding import move_to_index

type Request = tuple[Evaluator, chess.Board]  # a board waiting on the network, and which network


@dataclass(slots=True)
class MCTSNode:
    """W and Q are stored from the point of view of the player who moved into this node"""

    value_sum: float = 0.0
    visit_count: int = 0
    moves: list[chess.Move] = field(default_factory=list)
    priors: list[float] = field(default_factory=list)
    children: list["MCTSNode | None"] = field(default_factory=list)

    @property
    def is_expanded(self) -> bool:
        return bool(self.moves)

    @property
    def q(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def child(self, move: chess.Move) -> "MCTSNode | None":
        return self.children[self.moves.index(move)]

    def visit_counts(self) -> list[int]:
        """Visits per move, in the order of moves; 0 for children never created."""
        return [0 if child is None else child.visit_count for child in self.children]


class MCTSError(Exception):
    pass


def select_child(node: MCTSNode, c_puct: float) -> tuple[chess.Move, MCTSNode]:
    if not node.moves:
        raise MCTSError("select_child needs an expanded node")

    sqrt_n = math.sqrt(node.visit_count)
    best_index, best_score = 0, -math.inf

    for index, (prior, child) in enumerate(zip(node.priors, node.children, strict=True)):
        # An unvisited child has Q = 0 and sqrt_n / (1 + 0).
        score = c_puct * prior * sqrt_n if child is None else child.q + c_puct * prior * (sqrt_n / (1 + child.visit_count))
        if score > best_score:
            best_index, best_score = index, score

    child = node.children[best_index]

    if child is None:
        child = node.children[best_index] = MCTSNode()

    return node.moves[best_index], child


def terminal_value(board: chess.Board, draw_value: float = 0.0) -> float | None:
    outcome = board.outcome()
    if outcome is None and (board.halfmove_clock >= 100 or board.is_repetition(3)):  # check for optimization as claim_draw is very costly
        return draw_value
    if outcome is None:
        return None
    if outcome.winner is None:
        return draw_value

    return 1.0 if outcome.winner == board.turn else -1.0


def draw_value_for(board: chess.Board, root_color: chess.Color, contempt: float) -> float:
    """The root player dislikes draws (-contempt) and assumes its opponent welcomes them (+contempt): still zero-sum."""
    return -contempt if board.turn == root_color else contempt


def expand(node: MCTSNode, priors: dict[chess.Move, float]) -> None:
    node.moves = list(priors)
    node.priors = list(priors.values())
    node.children = [None] * len(node.moves)


def run_with[T](steps: Generator[chess.Board, Evaluation, T], evaluator: Evaluator) -> T:
    """Answer every board the generator yields with evaluator.evaluate: the batch-of-1 driver."""
    with closing(steps):  # if the evaluator raises, close() still runs the generator's finally blocks
        try:
            board = next(steps)
            while True:
                board = steps.send(evaluator.evaluate(board))
        except StopIteration as stop:
            return stop.value


def tagged[T](steps: Generator[chess.Board, Evaluation, T], evaluator: Evaluator) -> Generator[Request, Evaluation, T]:
    """Yield (evaluator, board) instead of board, so run_batched knows which network each board needs."""
    reply: Evaluation | None = None
    with closing(steps):
        while True:
            try:
                board = steps.send(reply)
            except StopIteration as stop:
                return stop.value
            reply = yield evaluator, board


def run_batched[T](generators: list[Generator[Request, Evaluation, T]]) -> list[T]:
    """Run many generators side by side: each round, every evaluator gets one batch with all the boards waiting on it.
    Results keep the input order."""
    results: list[T | None] = [None] * len(generators)
    waiting: dict[int, Request] = {}  # generator index -> the (evaluator, board) it waits on

    def advance(index: int, reply: Evaluation | None = None) -> None:
        try:
            waiting[index] = generators[index].send(reply)  # send(None) starts a fresh generator, like next()
        except StopIteration as stop:
            results[index] = stop.value
            waiting.pop(index, None)

    try:
        for index in range(len(generators)):
            advance(index)
        while waiting:
            groups: dict[int, list[int]] = {}  # id(evaluator) -> indices of the generators waiting on it
            for index, (evaluator, _) in waiting.items():
                groups.setdefault(id(evaluator), []).append(index)
            replies: dict[int, Evaluation] = {}
            for indices in groups.values():
                evaluator = waiting[indices[0]][0]
                batch = evaluator.evaluate_batch([waiting[index][1] for index in indices])
                replies.update(zip(indices, batch, strict=True))
            for index, reply in replies.items():  # only after every batch: advance() overwrites waiting[index]
                advance(index, reply)
    finally:
        for generator in generators:
            generator.close()
    return results  # type: ignore[return-value]  # every slot is filled once `waiting` is empty


def descend(root: MCTSNode, board: chess.Board, c_puct: float) -> list[MCTSNode]:
    node, path = root, [root]
    while node.is_expanded:
        move, node = select_child(node, c_puct)
        board.push(move)
        path.append(node)
    return path


# TODO: Could optimize by copying the board rather than pushing and popping, beware of the board.copy(stack=False) which loses the move history
def simulation_steps(root: MCTSNode, board: chess.Board, c_puct: float, contempt: float, root_color: chess.Color) -> Generator[chess.Board, Evaluation]:
    """One simulation. Yields the leaf board when it needs the network; the board is only valid until the reply is sent."""
    path = descend(root, board, c_puct)
    try:
        value = terminal_value(board, draw_value_for(board, root_color, contempt))
        if value is None:
            priors, value = yield board
            expand(path[-1], priors)
        backup(path, value)
    finally:
        for _ in range(len(path) - 1):
            board.pop()


def simulate(root: MCTSNode, board: chess.Board, evaluator: Evaluator, c_puct: float, contempt: float = 0.0) -> None:
    run_with(simulation_steps(root, board, c_puct, contempt, board.turn), evaluator)


def backup(path: list[MCTSNode], value: float) -> None:

    value = -value  # value is from the leaf's side to move, each node store the view of the player who moved into it
    for node in reversed(path):
        node.visit_count += 1
        node.value_sum += value
        value = -value


def add_dirichlet_noise(root: MCTSNode, alpha: float, epsilon: float, rng: np.random.Generator) -> None:
    noise = rng.dirichlet([alpha] * len(root.priors))
    root.priors = [(1 - epsilon) * prior + epsilon * eta for prior, eta in zip(root.priors, noise, strict=True)]


def _check_has_visits(root: MCTSNode) -> None:
    if not any(root.visit_counts()):
        raise MCTSError("The root has no visited children, run a search with num_simulations >= 2 first")


class MCTS:
    def __init__(self, evaluator: Evaluator, config: MCTSConfig, seed: int | None = None) -> None:
        self._evaluator = evaluator
        self._config = config
        self._rng = np.random.default_rng(seed)

    @property
    def evaluator(self) -> Evaluator:
        return self._evaluator

    def search(self, board: chess.Board, add_noise: bool = False) -> MCTSNode:
        return run_with(self.search_steps(board, add_noise), self._evaluator)

    def search_steps(self, board: chess.Board, add_noise: bool = False) -> Generator[chess.Board, Evaluation, MCTSNode]:
        """search() as a generator: yields every board that needs the network and expects (priors, value) back via send()."""
        if terminal_value(board) is not None:
            raise MCTSError(f"Game is over, can't search the tree. FEN: {board.fen()}")

        board = board.copy()
        root = MCTSNode()
        config = self._config

        # First simulation expands the root, then the Dirichlet noise goes on its priors; shouldn't be used in eval
        yield from simulation_steps(root, board, config.c_puct, config.draw_contempt, board.turn)
        if add_noise:
            add_dirichlet_noise(root, config.dirichlet_alpha, config.dirichlet_epsilon, self._rng)

        # simulation 2 to N
        for _ in range(config.num_simulations - 1):
            yield from simulation_steps(root, board, config.c_puct, config.draw_contempt, board.turn)

        return root

    def policy_target(self, root: MCTSNode, board: chess.Board) -> tuple[np.ndarray, np.ndarray]:
        _check_has_visits(root)
        indices = np.array([move_to_index(move, board.turn) for move in root.moves], dtype=np.int16)
        visits = np.array(root.visit_counts(), dtype=np.float32)

        return indices, visits / visits.sum()

    def select_move(self, root: MCTSNode, temperature: float) -> chess.Move:
        _check_has_visits(root)
        if temperature < 0:
            raise MCTSError(f"Temperature must be >= 0, got {temperature}")

        counts = root.visit_counts()
        if temperature == 0:
            return root.moves[max(range(len(counts)), key=counts.__getitem__)]

        probs = np.array(counts, dtype=np.float64)
        probs = (probs / probs.max()) ** (1 / temperature)
        probs /= probs.sum()
        return root.moves[self._rng.choice(len(root.moves), p=probs)]

    def root_value(self, root: MCTSNode) -> float:
        return -root.q
