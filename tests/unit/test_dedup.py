import math

import chess
import chess.pgn
import numpy as np
import pytest
from chess_games import FIXTURE, GAMES, SAMPLE_GAMES, game_from_uci

from chess_reinforce.environment.encoding import move_to_index
from chess_reinforce.supervised.config import DataConfig
from chess_reinforce.supervised.data_preparation import game_positions, position_key, split_of
from chess_reinforce.supervised.deduplication import Deduplicator, PositionStats, WeightedPosition, iter_weighted_positions, pack_planes, unpack_planes

SHARED_OPENING = ["sample04", "sample05"]  # the same 20 plies; a draw and a Black win, then sample05 plays 11. Qe2


def dedup_all(games: list[chess.pgn.Game], max_ply: int, weight=float) -> tuple[list[WeightedPosition], list[WeightedPosition]]:
    """(positions that passed straight through, merged positions)."""
    dedup = Deduplicator(max_ply, weight)
    passed = [w for game in games for p in game_positions(game) if (w := dedup.add(p)) is not None]
    return passed, list(dedup.results())


def find(records: list[WeightedPosition], planes: np.ndarray) -> WeightedPosition:
    return next(w for w in records if position_key(w.planes) == position_key(planes))


@pytest.mark.parametrize("name", GAMES)
def test_packed_planes_unpack_to_the_same_planes(name):
    for position in game_positions(GAMES[name]):
        bits, clock = pack_planes(position.planes)
        assert len(bits) == 152  # 19 planes of 64 squares, 8 squares per byte
        np.testing.assert_array_equal(unpack_planes(bits, clock), position.planes)


def test_shared_opening_merges_into_counts():
    passed, merged = dedup_all([GAMES[name] for name in SHARED_OPENING], max_ply=30)
    assert passed == []
    assert len(merged) == 21  # plies 0 to 19 shared, plus ply 20 that only sample05 reached
    assert sorted(int(w.move_counts.sum()) for w in merged) == [1] + [2] * 20


def test_merged_z_is_the_mean_result():
    _, merged = dedup_all([GAMES[name] for name in SHARED_OPENING], max_ply=30)
    assert merged[0].z == -0.5  # starting position, White to move: a draw (0) and a loss (-1)
    assert merged[1].z == 0.5  # after 1. e4, Black to move: a draw (0) and a win (+1)


def test_positions_from_max_ply_on_pass_straight_through():
    games = [GAMES[name] for name in SHARED_OPENING]
    passed, merged = dedup_all(games, max_ply=10)
    assert len(passed) == 21  # plies 10 to 19 of sample04, 10 to 20 of sample05
    assert len(merged) == 10
    deep = [p for game in games for p in game_positions(game) if p.ply >= 10]
    for w, position in zip(passed, deep, strict=True):
        assert w.weight == 1.0 and w.move_counts.sum() == 1
        assert w.legal_indices[w.move_counts.argmax()] == position.played  # the count is on the move actually played


def test_weight_function_is_applied():
    _, merged = dedup_all([GAMES[name] for name in SHARED_OPENING], max_ply=30, weight=math.sqrt)
    assert merged[0].weight == pytest.approx(math.sqrt(2))
    assert merged[-1].weight == 1.0  # ply 20, seen in sample05 only


def test_transposition_merges_with_both_moves_counted():
    games = [game_from_uci("g1f3 g8f6 b1c3 b8c6 e2e4"), game_from_uci("b1c3 b8c6 g1f3 g8f6 d2d4")]
    _, merged = dedup_all(games, max_ply=30)
    assert len(merged) == 8  # 10 positions; the start and the four-knights position at ply 4 are shared
    pi = find(merged, game_positions(games[0])[4].planes).to_sample().pi
    assert pi[move_to_index(chess.Move.from_uci("e2e4"), chess.WHITE)] == 0.5
    assert pi[move_to_index(chess.Move.from_uci("d2d4"), chess.WHITE)] == 0.5


def test_same_pieces_with_a_different_halfmove_clock_are_not_merged():
    games = [game_from_uci("e2e4 e7e5 g1f3 b8c6 f1c4"), game_from_uci("g1f3 b8c6 e2e4 e7e5 f1c4")]
    _, merged = dedup_all(games, max_ply=30)
    assert len(merged) == 9  # only the starting position is shared; at ply 4 the clocks are 2 and 0


def test_to_sample_gives_a_valid_sample():
    _, merged = dedup_all([GAMES[name] for name in SHARED_OPENING], max_ply=30)
    for w in merged:
        sample = w.to_sample()  # Sample.__post_init__ checks the shapes, that legal_pi sums to 1 and that z is in [-1, 1]
        assert sample.z == w.z
        assert sample.legal_pi.dtype == np.float32


def test_no_position_crosses_its_games_split():
    config = DataConfig(min_plies=1, val_fraction=0.3, test_fraction=0.3, dedup_plies=10, workers=1)
    kept = [FIXTURE[name] for name in ("sample01", "sample04", "sample05")]
    seed = next(s for s in range(100) if len({split_of(g.headers["Site"], s, 0.3, 0.3) for g in kept}) > 1)  # at least two splits used
    keys_by_split: dict[str, set[bytes]] = {}
    for game in kept:
        split = split_of(game.headers["Site"], seed, config.val_fraction, config.test_fraction)
        keys_by_split.setdefault(split, set()).update(position_key(p.planes) for p in game_positions(game))
    for split, weighted in iter_weighted_positions(SAMPLE_GAMES, config, seed):
        assert position_key(weighted.planes) in keys_by_split[split]  # every record comes from a game of its own split


def test_iter_weighted_positions_keeps_every_game_and_position():
    config = DataConfig(min_plies=1, dedup_plies=10, workers=1)  # keeps sample01 (7 plies), sample04 (20) and sample05 (21)
    position_stats = PositionStats()
    records = list(iter_weighted_positions(SAMPLE_GAMES, config, seed=0, position_stats=position_stats))
    assert sum(int(w.move_counts.sum()) for _, w in records) == 7 + 20 + 21  # every position counted exactly once
    assert len(records) == 21 + 14  # 21 deep positions; 14 merged: plies 0 to 2 shared by all, then 4 for sample01 and 7 for the other two
    train = position_stats.splits["train"]  # seed 0 puts all three games in train
    assert (train.games, train.positions, train.records, train.merged) == (3, 48, 35, 14)
    assert position_stats.splits["val"].games == position_stats.splits["test"].games == 0
