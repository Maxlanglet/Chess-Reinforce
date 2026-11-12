import multiprocessing
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import pytest

from chess_reinforce.environment.encoding import COLOUR_PLANE, REPETITION_PLANE, encode_board, index_to_move, move_to_index
from chess_reinforce.supervised.config import DataConfig
from chess_reinforce.supervised.data_preparation import Position, game_positions, iter_positions, result_for, split_of
from chess_reinforce.supervised.sources import iter_games

SAMPLE_GAMES = Path(__file__).parent.parent / "fixtures" / "sample_games.pgn"
FIXTURE = {game.headers["Site"].rsplit("/", 1)[-1]: game for game in iter_games(SAMPLE_GAMES)}
SPECIAL_MOVES = "e2e4 d7d5 e4e5 f7f5 e5f6 b8c6 f6g7 e8f7 g7h8n f7e6 g1f3 a7a5 f1e2 a5a4 e1g1"  # en passant, underpromotion with capture, castling
REPETITION = "g1f3 g8f6 f3g1 f6g8 g1f3"  # ply 4 is the starting position again


SITES = [f"https://lichess.org/{i}" for i in range(100_000)]


def game_from_uci(moves: str, result: str = "1-0", start: chess.Board | None = None) -> chess.pgn.Game:
    game = chess.pgn.Game()
    if start is not None:
        game.setup(start)
    game.headers["Result"] = result
    node: chess.pgn.GameNode = game
    for uci in moves.split():
        node = node.add_variation(chess.Move.from_uci(uci))
    return game


# sample03 and sample07 contain an illegal move, sample02 and sample09 are cut short: the filters drop them before S3
GAMES = {name: FIXTURE[name] for name in ("sample01", "sample04", "sample05", "sample06", "sample08")} | {"special": game_from_uci(SPECIAL_MOVES)}


def replayed(game: chess.pgn.Game) -> Iterator[tuple[chess.Board, chess.Move]]:
    """(board before the move, move) for every ply, the board with its full move stack."""
    board = game.board()
    for move in game.mainline_moves():
        yield board.copy(), move
        board.push(move)


def assert_same_position(a: Position, b: Position) -> None:
    np.testing.assert_array_equal(a.planes, b.planes)
    np.testing.assert_array_equal(a.legal_indices, b.legal_indices)
    assert (a.played, a.z, a.ply) == (b.played, b.z, b.ply)


@pytest.mark.parametrize(
    ("result", "turn", "expected"),
    [
        ("1-0", chess.WHITE, 1.0),
        ("1-0", chess.BLACK, -1.0),
        ("0-1", chess.WHITE, -1.0),
        ("0-1", chess.BLACK, 1.0),
        ("1/2-1/2", chess.WHITE, 0.0),
        ("1/2-1/2", chess.BLACK, 0.0),
    ],
)
def test_result_for(result, turn, expected):
    assert result_for(result, turn) == expected


@pytest.mark.parametrize("result", ["*", "?", ""])
def test_result_for_rejects_games_without_a_result(result):
    with pytest.raises(ValueError):
        result_for(result, chess.WHITE)


@pytest.mark.parametrize("name", GAMES)
def test_one_position_per_ply(name):
    positions = game_positions(GAMES[name])
    assert [position.ply for position in positions] == list(range(len(list(GAMES[name].mainline_moves()))))


@pytest.mark.parametrize("name", GAMES)
def test_played_move_is_always_legal(name):
    for position in game_positions(GAMES[name]):
        assert position.played in position.legal_indices


@pytest.mark.parametrize("name", GAMES)
def test_legal_indices_are_the_sorted_slots_of_every_legal_move(name):
    for position, (board, _) in zip(game_positions(GAMES[name]), replayed(GAMES[name]), strict=True):
        assert position.legal_indices.dtype == np.int16
        expected = sorted(move_to_index(move, board.turn) for move in board.legal_moves)
        assert position.legal_indices.tolist() == expected


@pytest.mark.parametrize("name", GAMES)
def test_played_index_decodes_to_the_played_move(name):
    for position, (board, move) in zip(game_positions(GAMES[name]), replayed(GAMES[name]), strict=True):
        assert index_to_move(position.played, board) == move


@pytest.mark.parametrize("name", GAMES)
def test_index_round_trips_for_every_legal_move_of_real_games(name):
    for board, _ in replayed(GAMES[name]):
        for move in board.legal_moves:
            assert index_to_move(move_to_index(move, board.turn), board) == move


@pytest.mark.parametrize("name", GAMES)
def test_planes_match_encode_board_on_the_replayed_board(name):
    for position, (board, _) in zip(game_positions(GAMES[name]), replayed(GAMES[name]), strict=True):
        assert position.planes.dtype == np.float32
        np.testing.assert_array_equal(position.planes, encode_board(board))


def test_black_positions_are_mirrored():
    after_e4 = game_positions(GAMES["sample01"])[1]  # Black to move
    my_pawns, their_pawns = after_e4.planes[0], after_e4.planes[6]
    assert my_pawns[1].all() and my_pawns.sum() == 8  # Black's pawns, seen from Black's side, on the second rank
    assert their_pawns[4, 4] == 1  # White's e4 pawn, mirrored to e5
    assert their_pawns[6].sum() == 7
    assert not after_e4.planes[COLOUR_PLANE].any()


def test_z_is_from_the_winners_point_of_view():
    white_wins, black_wins = game_positions(GAMES["sample01"]), game_positions(GAMES["sample05"])
    assert white_wins[0].z == 1.0 and white_wins[1].z == -1.0
    assert black_wins[0].z == -1.0 and black_wins[1].z == 1.0


@pytest.mark.parametrize("name", ["sample01", "sample05", "special"])
def test_z_alternates_with_the_side_to_move(name):
    z = [position.z for position in game_positions(GAMES[name])]
    assert all(z[i] == -z[i + 1] != 0 for i in range(len(z) - 1))


def test_z_is_zero_in_a_drawn_game():
    assert all(position.z == 0.0 for position in game_positions(GAMES["sample04"]))


@pytest.mark.parametrize("skip", [0, 1, 4, 10])
def test_skip_plies_only_drops_the_first_positions(skip):
    game = GAMES["sample05"]  # 21 plies, the half-move clock rises and resets
    full, skipped = game_positions(game), game_positions(game, skip_plies=skip)
    assert len(skipped) == len(full) - skip
    for a, b in zip(skipped, full[skip:], strict=True):
        assert_same_position(a, b)


def test_skip_plies_longer_than_the_game_gives_no_positions():
    assert game_positions(GAMES["sample01"], skip_plies=100) == []


def test_repetition_plane_is_set_after_a_repetition():
    positions = game_positions(game_from_uci(REPETITION, result="1/2-1/2"))
    assert [bool(position.planes[REPETITION_PLANE].all()) for position in positions] == [False, False, False, False, True]


def test_repetition_plane_survives_skip_plies():
    positions = game_positions(game_from_uci(REPETITION, result="1/2-1/2"), skip_plies=4)
    assert positions[0].planes[REPETITION_PLANE].all()


def test_replay_starts_from_the_games_starting_position():
    start = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
    positions = game_positions(game_from_uci("e2e4 e8d7", start=start))
    np.testing.assert_array_equal(positions[0].planes, encode_board(start))


def test_split_is_deterministic():
    assert split_of(SITES[0], 0, 0.02, 0.02) == "train"


def test_seed_changes_the_split():
    moved = sum(split_of(site, 0, 0.02, 0.02) != split_of(site, 1, 0.02, 0.02) for site in SITES[:1000])
    assert moved > sum(split_of(site, 0, 0.02, 0.02) != split_of(site, 0, 0.02, 0.02) for site in SITES[:1000])


def test_split_shares_match_the_fractions():
    counts = Counter(split_of(site, 0, 0.02, 0.02) for site in SITES)
    assert 0.018 < counts["val"] / len(SITES) < 0.022
    assert 0.018 < counts["test"] / len(SITES) < 0.022


def test_tiny_fractions_put_every_game_in_train():
    assert {split_of(site, 0, 0, 0) for site in SITES[:1000]} == {"train"}


def test_split_is_the_same_in_a_spawned_process():
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        in_worker = pool.starmap(split_of, [(site, 0, 0.02, 0.02) for site in SITES[:1000]])
    assert in_worker == [split_of(site, 0, 0.02, 0.02) for site in SITES[:1000]]


@pytest.mark.parametrize("workers", [1, 2])
def test_iter_positions_matches_game_positions_and_split_of(workers):
    config = DataConfig(min_plies=1, val_fraction=0.3, test_fraction=0.3)
    results = list(iter_positions(SAMPLE_GAMES, config, seed=0, workers=workers))
    expected = [FIXTURE[name] for name in ("sample01", "sample04", "sample05")]
    assert len(results) == len(expected)
    for (split, positions), game in zip(results, expected, strict=True):
        assert split == split_of(game.headers["Site"], 0, config.val_fraction, config.test_fraction)
        for a, b in zip(positions, game_positions(game), strict=True):
            assert_same_position(a, b)
