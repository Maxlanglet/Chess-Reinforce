import json
import zipfile
from pathlib import Path

import chess
import pytest
import zstandard

from chess_reinforce.supervised.config import DataConfig
from chess_reinforce.supervised.sources import (
    EvalStats,
    FilterStats,
    PositionEval,
    iter_evals,
    iter_filtered_games,
    iter_games,
    parse_eval_line,
    reject_headers,
    speed,
)

SAMPLE_GAMES = Path(__file__).parent.parent / "fixtures" / "sample_games.pgn"
SAMPLE_EVALS = Path(__file__).parent.parent / "fixtures" / "sample_evals.jsonl"
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
KEPT_HEADERS = {"Result": "1-0", "Termination": "Normal", "TimeControl": "600+0", "WhiteElo": "2100", "BlackElo": "2050"}
BAD_CASTLING = "r2qk3/2p1p1pr/1p1pPp1p/p1nPb1N1/3B4/2N5/PPP2PPP/R2Q1RK1 b Qq -"  # White's king has castled, yet "Q" is set


def compress(data: bytes, path: Path) -> Path:
    """Writes data as path's format: .zst, .zip (one member) or plain."""
    if path.suffix == ".zst":
        path.write_bytes(zstandard.ZstdCompressor().compress(data))
    elif path.suffix == ".zip":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(path.stem, data)
    else:
        path.write_bytes(data)
    return path


def test_bad_castling_rights_are_repaired_not_rejected():
    line = eval_line([{"pvs": [{"cp": 150, "line": "c7c6"}], "knodes": 1000, "depth": 30}], fen=BAD_CASTLING)
    position = parse_eval_line(line, min_depth=20)
    assert isinstance(position, PositionEval)
    assert position.fen == "r2qk3/2p1p1pr/1p1pPp1p/p1nPb1N1/3B4/2N5/PPP2PPP/R2Q1RK1 b q -"  # Black's "q" is still valid
    assert chess.Board(position.fen).is_valid()


def test_without_validation_castling_rights_are_left_as_they_are():
    line = eval_line([{"pvs": [{"cp": 150, "line": "c7c6"}], "knodes": 1000, "depth": 30}], fen=BAD_CASTLING)
    assert parse_eval_line(line, min_depth=20, validate=False).fen == BAD_CASTLING


def summary(path: Path) -> list[tuple[str, list[str]]]:
    return [(game.headers["Site"], [move.uci() for move in game.mainline_moves()]) for game in iter_games(path)]


@pytest.mark.parametrize("name", ["games.pgn.zst", "games.zip", "games.pgn"])
def test_every_format_reads_the_same_games(tmp_path, name):
    path = compress(SAMPLE_GAMES.read_bytes(), tmp_path / name)
    assert summary(path) == summary(SAMPLE_GAMES)


def test_games_come_in_file_order_with_headers_and_moves():
    games = list(iter_games(SAMPLE_GAMES))
    assert [game.headers["Site"][-2:] for game in games] == [f"{i:02}" for i in range(1, 10)]
    first = games[0]
    assert first.headers["WhiteElo"] == "2105"
    assert first.headers["Termination"] == "Normal"
    assert len(list(first.mainline_moves())) == 7
    assert first.end().board().is_checkmate()


def test_illegal_move_is_reported_not_raised():
    games = list(iter_games(SAMPLE_GAMES))
    assert not games[0].errors
    assert games[2].errors  # 2. Ke3 is illegal: python-chess records it and stops the mainline there
    assert [move.uci() for move in games[2].mainline_moves()] == ["e2e4", "e7e5"]


@pytest.mark.parametrize("name", ["big.pgn.zst", "big.pgn"])
def test_streams_without_reading_the_whole_file(tmp_path, name):
    """Invalid UTF-8 at the very end: reading everything fails, so the first game must arrive before the reader gets there."""
    game = SAMPLE_GAMES.read_bytes().split(b"\n\n[Event")[0] + b"\n\n"
    path = compress(game * 2_000 + b"\xff\xfe", tmp_path / name)

    games = iter_games(path)
    assert next(games).headers["Site"].endswith("01")
    with pytest.raises(UnicodeDecodeError):
        list(games)


def test_zip_with_several_files_is_rejected(tmp_path):
    path = tmp_path / "two.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a.pgn", "")
        archive.writestr("b.pgn", "")
    with pytest.raises(ValueError, match="one file"):
        next(iter_games(path))


@pytest.mark.parametrize(
    ("time_control", "expected"),
    [
        ("15+0", "ultrabullet"),
        ("30+0", "bullet"),
        ("120+1", "bullet"),  # 160 s
        ("180+0", "blitz"),
        ("120+2", "blitz"),  # 200 s: the increment counts 40 times
        ("480+0", "rapid"),
        ("600+5", "rapid"),
        ("900+15", "classical"),  # exactly 1500 s
        ("-", "correspondence"),
    ],
)
def test_speed_follows_lichess_classes(time_control, expected):
    assert speed(time_control) == expected


@pytest.mark.parametrize("time_control", ["?", "", "abc", "600"])
def test_unreadable_time_control_raises(time_control):
    with pytest.raises(ValueError):
        speed(time_control)


def test_good_headers_pass():
    assert reject_headers(KEPT_HEADERS, DataConfig()) is None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"Result": "*"}, "no_result"),
        ({"Termination": "Time forfeit"}, "termination"),
        ({"Termination": "Abandoned"}, "termination"),
        ({"TimeControl": "60+0"}, "speed"),
        ({"TimeControl": "?"}, "bad_time_control"),
        ({"WhiteElo": "?"}, "missing_rating"),
        ({"BlackElo": "1999"}, "low_rating"),
        ({"WhiteElo": "2000", "BlackElo": "2000"}, None),  # the threshold itself is kept
    ],
)
def test_each_header_check(change, reason):
    assert reject_headers(KEPT_HEADERS | change, DataConfig()) == reason


def test_missing_headers_are_rejected_not_raised():
    assert reject_headers({}, DataConfig()) == "no_result"
    assert reject_headers({key: value for key, value in KEPT_HEADERS.items() if key != "BlackElo"}, DataConfig()) == "missing_rating"


def test_first_failing_check_names_the_reason():
    assert reject_headers(KEPT_HEADERS | {"Result": "*", "Termination": "Abandoned", "BlackElo": "1200"}, DataConfig()) == "no_result"


def test_thresholds_come_from_the_config():
    assert reject_headers(KEPT_HEADERS, DataConfig(min_rating=2200)) == "low_rating"
    assert reject_headers(KEPT_HEADERS | {"TimeControl": "180+0"}, DataConfig(speeds=("rapid", "classical"))) == "speed"
    assert reject_headers(KEPT_HEADERS | {"Termination": "Time forfeit"}, DataConfig(terminations=("Normal", "Time forfeit"))) is None


def filtered(path: Path, config: DataConfig) -> tuple[list[str], FilterStats]:
    stats = FilterStats()
    sites = [game.headers["Site"][-2:] for game in iter_filtered_games(path, config, stats)]
    return sites, stats


@pytest.mark.parametrize("name", ["games.pgn.zst", "games.pgn"])
def test_sample_file_keeps_and_drops_the_right_games(tmp_path, name):
    sites, stats = filtered(compress(SAMPLE_GAMES.read_bytes(), tmp_path / name), DataConfig())
    assert sites == ["04", "05"]
    assert stats.rejected == {
        "too_short": 1,  # 01: 7 plies
        "termination": 1,  # 02: time forfeit
        "parse_error": 1,  # 03: illegal move
        "low_rating": 1,  # 06: 1999
        "speed": 1,  # 07: bullet
        "missing_rating": 1,  # 08: "?"
        "no_result": 1,  # 09: "*"
    }
    assert stats.seen == 9
    assert stats.kept + stats.rejected.total() == stats.seen
    assert stats.kept_with_evals == 1  # 05


def test_moves_of_rejected_headers_are_not_parsed():
    """07 is bullet and has an illegal move: it is counted as speed, because its moves were skipped unread."""
    _, stats = filtered(SAMPLE_GAMES, DataConfig())
    assert stats.rejected["speed"] == 1
    assert stats.rejected["parse_error"] == 1  # 03 only


def test_min_plies_is_inclusive():
    assert filtered(SAMPLE_GAMES, DataConfig(min_plies=20))[0] == ["04", "05"]  # 04 has exactly 20 plies
    sites, stats = filtered(SAMPLE_GAMES, DataConfig(min_plies=21))
    assert sites == ["05"]
    assert stats.rejected["too_short"] == 2


def test_require_evals_keeps_only_analysed_games():
    sites, stats = filtered(SAMPLE_GAMES, DataConfig(require_evals=True))
    assert sites == ["05"]
    assert stats.rejected["no_evals"] == 1
    assert stats.kept_with_evals == 1


def test_summary_lists_every_reason():
    _, stats = filtered(SAMPLE_GAMES, DataConfig())
    text = stats.summary()
    assert "9 games seen, 2 kept" in text
    for reason in stats.rejected:
        assert reason in text


def eval_line(evals: list, fen: str = START) -> str:
    return json.dumps({"fen": fen, "evals": evals})


def evals_of(path: Path, config: DataConfig, validate: bool = True) -> tuple[list[PositionEval], EvalStats]:
    stats = EvalStats()
    return list(iter_evals(path, config, stats, validate)), stats


@pytest.mark.parametrize("name", ["evals.jsonl.zst", "evals.jsonl"])
def test_sample_evals_keep_and_reject_the_right_lines(tmp_path, name):
    kept, stats = evals_of(compress(SAMPLE_EVALS.read_bytes(), tmp_path / name), DataConfig())
    assert [position.best_move for position in kept] == ["e2e4", "e7e5", "a1a8", "a8a1"]
    assert stats.rejected == {"illegal_move": 1, "bad_fen": 1, "no_eval": 1, "malformed": 1, "shallow": 1}
    assert stats.seen == 9
    assert stats.kept + stats.rejected.total() == stats.seen


def test_deepest_evaluation_wins_even_when_not_first():
    first = next(iter_evals(SAMPLE_EVALS, DataConfig()))
    assert first == PositionEval(fen=START, depth=40, knodes=50000, white_cp=18, white_mate=None, best_move="e2e4")


def test_equal_depth_goes_to_the_most_nodes():
    second = list(iter_evals(SAMPLE_EVALS, DataConfig()))[1]
    assert (second.depth, second.knodes, second.white_cp, second.best_move) == (30, 900, 31, "e7e5")


def test_scores_stay_from_whites_point_of_view():
    kept, _ = evals_of(SAMPLE_EVALS, DataConfig())
    black_to_move_up_a_little, white_mates, black_mates = kept[1], kept[2], kept[3]
    assert " b " in black_to_move_up_a_little.fen and black_to_move_up_a_little.white_cp == 31  # Black to move, White better: not flipped
    assert (white_mates.white_cp, white_mates.white_mate) == (None, 1)
    assert " b " in black_mates.fen and black_mates.white_mate == -1


def test_fen_without_move_counters_loads():
    for position in iter_evals(SAMPLE_EVALS, DataConfig()):
        board = chess.Board(position.fen)
        assert board.halfmove_clock == 0
        assert board.is_legal(chess.Move.from_uci(position.best_move))


def test_min_depth_comes_from_the_config():
    kept, stats = evals_of(SAMPLE_EVALS, DataConfig(min_eval_depth=0))
    assert len(kept) == 5
    assert "shallow" not in stats.rejected
    kept, stats = evals_of(SAMPLE_EVALS, DataConfig(min_eval_depth=41))
    assert [position.white_mate for position in kept] == [1, -1]  # mates are reported at depth 245


def test_without_validation_bad_positions_get_through():
    kept, stats = evals_of(SAMPLE_EVALS, DataConfig(), validate=False)
    assert len(kept) == 6  # the illegal move and the board without a black king are no longer caught
    assert "illegal_move" not in stats.rejected
    assert "bad_fen" not in stats.rejected


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("not json", "malformed"),
        ('{"evals": []}', "malformed"),  # no fen
        (eval_line([{"pvs": [{"line": "e2e4"}], "knodes": 1, "depth": 30}]), "malformed"),  # neither cp nor mate
        (eval_line([{"pvs": [{"cp": 1, "mate": 2, "line": "e2e4"}], "knodes": 1, "depth": 30}]), "malformed"),  # both
        (eval_line([{"pvs": [], "knodes": 1, "depth": 30}]), "no_eval"),
        (eval_line([{"pvs": [{"cp": 1, "line": ""}], "knodes": 1, "depth": 30}]), "no_eval"),
        (eval_line([{"pvs": [{"cp": 1, "line": "e2e4"}], "knodes": 1, "depth": 30}], fen="not a fen"), "bad_fen"),
        (eval_line([{"pvs": [{"cp": 1, "line": "zz99"}], "knodes": 1, "depth": 30}]), "illegal_move"),  # not even UCI
    ],
)
def test_each_line_check(line, reason):
    assert parse_eval_line(line, min_depth=20) == reason


@pytest.mark.parametrize("name", ["big.jsonl.zst", "big.jsonl"])
def test_evals_stream_without_reading_the_whole_file(tmp_path, name):
    line = SAMPLE_EVALS.read_bytes().splitlines(keepends=True)[0]
    path = compress(line * 2_000 + b"\xff\xfe", tmp_path / name)

    positions = iter_evals(path, DataConfig())
    assert next(positions).best_move == "e2e4"
    with pytest.raises(UnicodeDecodeError):
        list(positions)


def test_eval_summary_lists_every_reason():
    _, stats = evals_of(SAMPLE_EVALS, DataConfig())
    text = stats.summary()
    assert "9 positions seen, 4 kept" in text
    for reason in stats.rejected:
        assert reason in text
