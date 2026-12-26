import warnings

import chess
import numpy as np
import pytest

from chess_reinforce.algorithms.evaluator import Evaluator, UniformEvaluator
from chess_reinforce.algorithms.mcts import (
    MCTS,
    MCTSError,
    MCTSNode,
    add_dirichlet_noise,
    backup,
    draw_value_for,
    expand,
    run_batched,
    select_child,
    simulate,
    tagged,
    terminal_value,
)
from chess_reinforce.algorithms.mcts_config import MCTSConfig
from chess_reinforce.environment.encoding import dense_policy, index_to_move, legal_mask, move_to_index

WHITE_MATES_IN_ONE = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"  # Qxf7#
BLACK_MATES_IN_ONE = "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2"  # Qh4#
BLACK_MUST_DEFEND_F7 = "r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3"
WHITE_IS_MATED = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
STALEMATE = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
BARE_KINGS = "8/8/8/4k3/8/8/8/4K3 w - - 0 1"
STALEMATE_AVAILABLE = "k7/8/2Q5/8/8/8/8/7K w - - 0 1"  # Qb6 or Qc7 stalemates the black king
FIFTY_MOVES = "8/8/8/4k3/8/8/4K3/7R w - - 100 80"  # K+R vs K: enough material, so only the fifty-move rule ends it


class FailingEvaluator:
    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        raise AssertionError("terminal positions must not be evaluated")


class FailsOnSecondCall:
    def __init__(self) -> None:
        self._calls = 0

    def evaluate(self, board: chess.Board) -> tuple[dict[chess.Move, float], float]:
        self._calls += 1
        if self._calls == 2:
            raise RuntimeError("evaluator failure")
        return UniformEvaluator().evaluate(board)


def run_simulations(board: chess.Board, simulations: int, evaluator: Evaluator | None = None) -> MCTSNode:
    root = MCTSNode()
    for _ in range(simulations):
        simulate(root, board, evaluator or UniformEvaluator(), c_puct=1.5)
    return root

def most_visited(root: MCTSNode) -> chess.Move:
    counts = root.visit_counts()
    return root.moves[max(range(len(counts)), key=counts.__getitem__)]


def search(fen: str, simulations: int = 200, seed: int = 0, add_noise: bool = False) -> tuple[MCTS, MCTSNode, chess.Board]:
    board = chess.Board(fen)
    mcts = MCTS(UniformEvaluator(), MCTSConfig(num_simulations=simulations), seed=seed)
    return mcts, mcts.search(board, add_noise=add_noise), board


def root_with_visits(visits: list[int]) -> MCTSNode:
    moves = list(chess.Board().legal_moves)[: len(visits)]
    return node_with_children({move: (0.1, count, 0.0) for move, count in zip(moves, visits, strict=True)}, visit_count=sum(visits) + 1)



def assert_visit_counts_add_up(node: MCTSNode) -> None:
    if not node.is_expanded:
        return
    assert node.visit_count == 1 + sum(node.visit_counts())
    for child in node.children:
        if child is not None:
            assert_visit_counts_add_up(child)

def node_with_children(children: dict[chess.Move, tuple[float, int, float]], visit_count: int) -> MCTSNode:
    """children: move -> (prior, visits, value_sum). A child with 0 visits stays uncreated, as in a real search."""
    node = MCTSNode(visit_count=visit_count)
    expand(node, {move: prior for move, (prior, _, _) in children.items()})
    for index, (_, visits, value_sum) in enumerate(children.values()):
        if visits:
            node.children[index] = MCTSNode(value_sum=value_sum, visit_count=visits)
    return node


# Selection


def test_draw_claimable_only_with_the_next_move_is_not_terminal() -> None:
    board = chess.Board()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]:  # f6g8 would repeat the start a third time
        board.push_uci(uci)
    assert board.can_claim_threefold_repetition()
    assert terminal_value(board) is None
    board.push_uci("f6g8")
    assert terminal_value(board) == 0.0


def test_selects_highest_prior_when_all_unvisited() -> None:
    a, b = chess.Move.from_uci("e2e4"), chess.Move.from_uci("d2d4")
    root = node_with_children({a: (0.3, 0, 0.0), b: (0.7, 0, 0.0)}, visit_count=1)
    assert select_child(root, c_puct=1.5)[0] == b


def test_unexpanded_node_raises() -> None:
    with pytest.raises(MCTSError):
        select_child(MCTSNode(visit_count=3), c_puct=1.5)


def test_selects_highest_q_with_equal_priors_and_visits() -> None:
    a, b = chess.Move.from_uci("e2e4"), chess.Move.from_uci("d2d4")
    root = node_with_children({a: (0.5, 10, 1.0), b: (0.5, 10, 4.0)}, visit_count=21)

    move, _ = select_child(root, c_puct=1.5)
    assert move == b


def test_neglected_move_is_eventually_selected() -> None:
    a, b = chess.Move.from_uci("e2e4"), chess.Move.from_uci("d2d4")
    root = node_with_children({a: (0.5, 100, 90.0), b: (0.01, 0, 0.0)}, visit_count=101)
    assert select_child(root, c_puct=1.5)[0] == a
    root.visit_count = 1_000_000
    assert select_child(root, c_puct=1.5)[0] == b


# Terminal positions and expansion


@pytest.mark.parametrize(
    ("fen", "moves", "expected"),
    [
        (WHITE_IS_MATED, [], -1.0),
        (WHITE_MATES_IN_ONE, ["h5f7"], -1.0),  # Black is mated
        (STALEMATE, [], 0.0),
        (BARE_KINGS, [], 0.0),
        (FIFTY_MOVES, [], 0.0),
        (chess.STARTING_FEN, ["g1f3", "g8f6", "f3g1", "f6g8"] * 2, 0.0),  # threefold repetition
    ],
)
def test_terminal_value(fen: str, moves: list[str], expected: float) -> None:
    board = chess.Board(fen)
    for uci in moves:
        board.push_uci(uci)
    assert terminal_value(board) == expected


def test_start_position_is_not_terminal() -> None:
    assert terminal_value(chess.Board()) is None


def test_expand_stores_moves_and_priors_without_creating_children() -> None:
    board = chess.Board()
    priors, _ = UniformEvaluator().evaluate(board)
    node = MCTSNode()
    expand(node, priors)

    assert node.moves == list(priors)
    assert node.priors == list(priors.values())
    assert node.children == [None] * len(node.moves)


def test_a_search_only_creates_the_children_it_visits() -> None:
    _, root, _ = search(chess.STARTING_FEN, simulations=10)
    created = [child for child in root.children if child is not None]
    assert len(created) < len(root.moves)  # 20 legal moves, 9 simulations below the root
    assert all(child.visit_count > 0 for child in created)


def test_simulate_does_not_call_the_evaluator_on_a_finished_game() -> None:
    root = MCTSNode() 
    simulate(root, chess.Board(WHITE_IS_MATED), FailingEvaluator(), c_puct=1.5)
    assert root.q == 1.0  # stored for the player who moved into the root: Black, who mated
    assert not root.is_expanded


def test_simulate_expands_a_new_position() -> None:
    root = MCTSNode() 
    simulate(root, chess.Board(), UniformEvaluator(), c_puct=1.5)
    assert root.is_expanded
    assert root.visit_count == 1


# Backpropagation and signs


def test_backup_flips_the_sign_at_every_level() -> None:
    root, middle, leaf = MCTSNode(), MCTSNode(), MCTSNode()
    backup([root, middle, leaf], value=0.5)

    assert (leaf.value_sum, middle.value_sum, root.value_sum) == (-0.5, 0.5, -0.5)
    assert root.visit_count == middle.visit_count == leaf.visit_count == 1


@pytest.mark.parametrize(("fen", "mate"), [(WHITE_MATES_IN_ONE, "h5f7"), (BLACK_MATES_IN_ONE, "d8h4")])
def test_finds_mate_in_one(fen: str, mate: str) -> None:
    root = run_simulations(chess.Board(fen), 200)
    assert most_visited(root) == chess.Move.from_uci(mate)


def test_avoids_a_move_that_allows_mate_in_one() -> None:
    board = chess.Board(BLACK_MUST_DEFEND_F7)
    losing = set()
    for move in board.legal_moves:
        board.push(move)
        if any(board.gives_check(reply) and _is_mate_after(board, reply) for reply in board.legal_moves):
            losing.add(move)
        board.pop()

    root = run_simulations(board, 2000)
    assert losing
    assert most_visited(root) not in losing


def _is_mate_after(board: chess.Board, move: chess.Move) -> bool:
    board.push(move)
    mate = board.is_checkmate()
    board.pop()
    return mate


def test_visit_counts_add_up_in_the_whole_tree() -> None:
    assert_visit_counts_add_up(run_simulations(chess.Board(), 300))


def test_simulate_restores_the_board() -> None:
    board = chess.Board(WHITE_MATES_IN_ONE)
    fen, stack = board.fen(), list(board.move_stack)
    run_simulations(board, 100)
    assert (board.fen(), board.move_stack) == (fen, stack)


def test_simulate_restores_the_board_when_the_evaluator_raises() -> None:
    board = chess.Board()
    root = MCTSNode() 
    evaluator = FailsOnSecondCall()
    simulate(root, board, evaluator, c_puct=1.5)
    with pytest.raises(RuntimeError):
        simulate(root, board, evaluator, c_puct=1.5)
    assert board.fen() == chess.STARTING_FEN
    assert not board.move_stack


# Search loop and root


def test_search_counts_the_root_expansion_as_the_first_simulation() -> None:
    _, root, _ = search(chess.STARTING_FEN, simulations=50)
    assert root.visit_count == 50
    assert sum(root.visit_counts()) == 49


def test_search_on_a_finished_game_raises() -> None:
    with pytest.raises(MCTSError):
        search(WHITE_IS_MATED)


def test_search_does_not_change_the_callers_board() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    MCTS(UniformEvaluator(), MCTSConfig(num_simulations=50)).search(board, add_noise=True)
    assert board.fen() == chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").fen()
    assert board.move_stack == [chess.Move.from_uci("e2e4")]


class RecordingEvaluator(UniformEvaluator):
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def evaluate_batch(self, boards: list[chess.Board]) -> list[tuple[dict[chess.Move, float], float]]:
        self.batch_sizes.append(len(boards))
        return super().evaluate_batch(boards)


def test_batched_searches_match_one_by_one_searches() -> None:
    fens = [chess.STARTING_FEN, WHITE_MATES_IN_ONE, BLACK_MUST_DEFEND_F7]
    config = MCTSConfig(num_simulations=60)

    def visits(root: MCTSNode) -> dict[chess.Move, int]:
        return dict(zip(root.moves, root.visit_counts(), strict=True))

    alone = [MCTS(UniformEvaluator(), config, seed=i).search(chess.Board(fen), add_noise=True) for i, fen in enumerate(fens)]
    evaluator = RecordingEvaluator()
    steps = [tagged(MCTS(evaluator, config, seed=i).search_steps(chess.Board(fen), add_noise=True), evaluator) for i, fen in enumerate(fens)]
    batched = run_batched(steps)

    assert [visits(root) for root in batched] == [visits(root) for root in alone]
    assert evaluator.batch_sizes[0] == len(fens)


def test_dirichlet_noise_keeps_a_distribution() -> None:
    root = MCTSNode()
    expand(root, UniformEvaluator().evaluate(chess.Board())[0])
    before = list(root.priors)
    add_dirichlet_noise(root, alpha=0.3, epsilon=0.25, rng=np.random.default_rng(0))
    assert sum(root.priors) == pytest.approx(1.0)
    assert all(p >= 0 for p in root.priors)
    assert root.priors != before


def test_zero_epsilon_leaves_the_priors_unchanged() -> None:
    root = MCTSNode()
    expand(root, UniformEvaluator().evaluate(chess.Board())[0])
    before = list(root.priors)
    add_dirichlet_noise(root, alpha=0.3, epsilon=0.0, rng=np.random.default_rng(0))
    assert root.priors == before


def test_search_is_reproducible_with_a_seed() -> None:
    def visits(seed: int) -> list[int]:
        _, root, _ = search(chess.STARTING_FEN, simulations=100, seed=seed, add_noise=True)
        return root.visit_counts()

    assert visits(1) == visits(1)
    assert visits(1) != visits(2)


# From visits to a move and a target


@pytest.mark.parametrize(("fen", "mate"), [(WHITE_MATES_IN_ONE, "h5f7"), (BLACK_MATES_IN_ONE, "d8h4")])
def test_policy_target_uses_the_side_to_moves_indices(fen: str, mate: str) -> None:
    mcts, root, board = search(fen)
    pi = dense_policy(*mcts.policy_target(root, board))

    assert pi.sum() == pytest.approx(1.0)
    assert not pi[~legal_mask(board)].any()
    best = int(pi.argmax())
    assert best == move_to_index(chess.Move.from_uci(mate), board.turn)
    assert index_to_move(best, board) == chess.Move.from_uci(mate)


def test_zero_temperature_plays_the_most_visited_move() -> None:
    mcts = MCTS(UniformEvaluator(), MCTSConfig(), seed=0)
    root = root_with_visits([5, 40, 10])
    expected = root.moves[1]
    assert all(mcts.select_move(root, temperature=0) == expected for _ in range(20))


def test_temperature_one_samples_in_proportion_to_visits() -> None:
    mcts = MCTS(UniformEvaluator(), MCTSConfig(), seed=0)
    root = root_with_visits([600, 150, 40, 9])
    moves = root.moves
    draws = [mcts.select_move(root, temperature=1.0) for _ in range(10_000)]
    frequencies = [draws.count(move) / len(draws) for move in moves]
    assert frequencies == pytest.approx([600 / 799, 150 / 799, 40 / 799, 9 / 799], abs=0.02)


def test_small_temperature_does_not_overflow() -> None:
    mcts = MCTS(UniformEvaluator(), MCTSConfig(), seed=0)
    root = root_with_visits([5000, 4999])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert mcts.select_move(root, temperature=0.01) in root.moves


def test_negative_temperature_raises() -> None:
    mcts = MCTS(UniformEvaluator(), MCTSConfig(), seed=0)
    with pytest.raises(MCTSError):
        mcts.select_move(root_with_visits([3, 1]), temperature=-1.0)


def test_root_value_is_positive_when_the_side_to_move_mates() -> None:
    mcts, root, _ = search(WHITE_MATES_IN_ONE)
    assert mcts.root_value(root) > 0.9


def test_config_rejects_a_single_simulation() -> None:
    with pytest.raises(ValueError):
        MCTSConfig(num_simulations=1)


@pytest.mark.parametrize(("contempt", "expected"), [(0.0, 0.0), (0.5, -0.5)])
def test_contempt_makes_stalemate_unattractive_for_the_root_player(contempt: float, expected: float) -> None:
    board = chess.Board(STALEMATE_AVAILABLE)
    mcts = MCTS(UniformEvaluator(), MCTSConfig(num_simulations=300, draw_contempt=contempt), seed=0)
    root = mcts.search(board)

    for uci in ("c6b6", "c6c7"):
        assert root.child(chess.Move.from_uci(uci)).q == pytest.approx(expected)  # stored from the mover's (White's) view


def test_contempt_does_not_change_the_most_visited_move_without_draws() -> None:
    board = chess.Board(WHITE_MATES_IN_ONE)
    mcts = MCTS(UniformEvaluator(), MCTSConfig(num_simulations=200, draw_contempt=0.3, dirichlet_epsilon=0.0), seed=0)
    root = mcts.search(board)

    assert mcts.select_move(root, temperature=0) == chess.Move.from_uci("h5f7")


def test_draw_value_is_zero_sum_around_the_root() -> None:
    board = chess.Board()
    assert draw_value_for(board, chess.WHITE, 0.2) == -0.2  # the root player is to move
    assert draw_value_for(board, chess.BLACK, 0.2) == 0.2  # the opponent is to move
