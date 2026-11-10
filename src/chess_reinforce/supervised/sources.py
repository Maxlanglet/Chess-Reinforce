"""Streaming readers for the Lichess files, straight from the compressed downloads: nothing is decompressed to disk."""

import io
import json
import zipfile
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

import chess.pgn
import zstandard

from chess_reinforce.supervised.config import DataConfig, Speed

RESULTS = frozenset({"1-0", "0-1", "1/2-1/2"})


@contextmanager
def open_text(path: Path) -> Iterator[TextIO]:
    """A text stream over a .zst, a .zip holding one file (the Elite Database) or a plain file, decompressed as it is read."""
    if path.suffix == ".zst":
        with path.open("rb") as raw, io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8") as text:
            yield text
    elif path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = archive.namelist()
            if len(members) != 1:
                raise ValueError(f"{path}: expected one file in the archive, found {len(members)}")
            with archive.open(members[0]) as binary, io.TextIOWrapper(binary, encoding="utf-8") as text:
                yield text
    else:
        with path.open(encoding="utf-8") as text:
            yield text


def iter_games(path: Path) -> Iterator[chess.pgn.Game]:
    """Games one at a time, in file order. A game with an illegal or unreadable move is yielded with game.errors set, not raised."""
    with open_text(path) as text:
        while (game := chess.pgn.read_game(text)) is not None:
            yield game


def speed(time_control: str) -> Speed:
    """Lichess's classes from the TimeControl header ("600+5"): estimated duration = base + 40 x increment, in seconds."""
    if time_control == "-":
        return "correspondence"
    base, increment = (int(part) for part in time_control.split("+"))  # ValueError on anything else
    duration = base + 40 * increment
    if duration < 30:
        return "ultrabullet"
    if duration < 180:
        return "bullet"
    if duration < 480:
        return "blitz"
    if duration < 1500:
        return "rapid"
    return "classical"


def _rating(value: str | None) -> int | None:
    return int(value) if value is not None and value.isdigit() else None


def reject_headers(headers: Mapping[str, str], config: DataConfig) -> str | None:
    """Why the headers alone rule the game out, or None. The first failing check names the reason, so the counts add up to the total."""
    if headers.get("Result") not in RESULTS:
        return "no_result"
    if headers.get("Termination") not in config.terminations:
        return "termination"
    try:
        game_speed = speed(headers.get("TimeControl", "?"))
    except ValueError:
        return "bad_time_control"
    if game_speed not in config.speeds:
        return "speed"
    white, black = _rating(headers.get("WhiteElo")), _rating(headers.get("BlackElo"))
    if white is None or black is None:
        return "missing_rating"
    if min(white, black) < config.min_rating:
        return "low_rating"
    return None


def has_evals(game: chess.pgn.Game) -> bool:
    """Whether Lichess's server analysis left [%eval] comments on the moves."""
    return any(node.eval() is not None for node in game.mainline())


def reject_moves(game: chess.pgn.Game, config: DataConfig) -> str | None:
    """Why a parsed game is ruled out, or None. Only for games whose headers passed."""
    if game.errors:
        return "parse_error"
    if sum(1 for _ in game.mainline_moves()) < config.min_plies:
        return "too_short"
    if config.require_evals and not has_evals(game):
        return "no_evals"
    return None


class _HeaderFilter(chess.pgn.GameBuilder[chess.pgn.Game]):
    """Builds the game only if reject_headers lets it through; otherwise read_game skips the moves without parsing them."""

    def __init__(self, config: DataConfig) -> None:
        super().__init__()
        self.config = config
        self.rejection: str | None = None

    def end_headers(self) -> chess.pgn.SkipType | None:
        self.rejection = reject_headers(self.game.headers, self.config)
        return chess.pgn.SKIP if self.rejection else None

    def handle_error(self, error: Exception) -> None:
        self.game.errors.append(error)  # counted as parse_error; the default also logs every one


def _summary(what: str, seen: int, kept: int, rejected: Counter[str]) -> list[str]:
    share = kept / seen if seen else 0.0
    lines = [f"{seen:,} {what} seen, {kept:,} kept ({share:.1%})"]
    return lines + [f"  {reason:<18}{count:>12,}  {count / seen:6.1%}" for reason, count in rejected.most_common()]


@dataclass
class FilterStats:
    seen: int = 0
    kept: int = 0
    kept_with_evals: int = 0
    rejected: Counter[str] = field(default_factory=Counter)  # reason -> games

    def summary(self) -> str:
        lines = _summary("games", self.seen, self.kept, self.rejected)
        lines[0] += f", {self.kept_with_evals:,} of the kept ones with [%eval]"
        return "\n".join(lines)


def iter_filtered_games(path: Path, config: DataConfig, stats: FilterStats | None = None, limit: int | None = None) -> Iterator[chess.pgn.Game]:
    """The games that pass every filter, in file order. Each rejected game is counted in stats under its first failing reason;
    the moves of a game are only parsed if its headers pass."""
    stats = stats if stats is not None else FilterStats()
    builder = _HeaderFilter(config)
    with open_text(path) as text:
        while (limit is None or stats.seen < limit) and (game := chess.pgn.read_game(text, Visitor=lambda: builder)) is not None:
            stats.seen += 1
            reason = builder.rejection or reject_moves(game, config)
            if reason:
                stats.rejected[reason] += 1
                continue
            stats.kept += 1
            stats.kept_with_evals += has_evals(game)
            yield game


@dataclass(frozen=True, slots=True)
class PositionEval:
    """A position from the evaluations database with its deepest evaluation. Scores are from White's point of view, as in the file."""

    fen: str  # 4 fields: no half-move clock or move number
    depth: int
    knodes: int
    white_cp: int | None  # exactly one of white_cp and white_mate is set
    white_mate: int | None  # > 0: White mates in that many moves, < 0: Black does
    best_move: str  # UCI, the first move of the best line


@dataclass
class EvalStats:
    seen: int = 0
    kept: int = 0
    rejected: Counter[str] = field(default_factory=Counter)  # reason -> positions

    def summary(self) -> str:
        return "\n".join(_summary("positions", self.seen, self.kept, self.rejected))


def parse_eval_line(line: str, min_depth: int, validate: bool = True) -> PositionEval | str:
    """The position's deepest evaluation (ties: the most nodes) and its best line, or why the line is rejected.
    validate builds the board to check the FEN and the move: about 90% of the cost."""
    try:
        record = json.loads(line)
        fen = record["fen"]
        evals = record["evals"]
        if not evals:
            return "no_eval"
        deepest = max(evals, key=lambda evaluation: (evaluation["depth"], evaluation["knodes"]))
        if not deepest["pvs"]:
            return "no_eval"
        best = deepest["pvs"][0]
        cp, mate, moves = best.get("cp"), best.get("mate"), best["line"].split()
    except (ValueError, KeyError, TypeError, AttributeError):  # json.JSONDecodeError is a ValueError
        return "malformed"
    if (cp is None) == (mate is None):
        return "malformed"
    if not moves:
        return "no_eval"
    if deepest["depth"] < min_depth:
        return "shallow"

    if validate:
        try:
            board = chess.Board(fen)
            if board.status() == chess.STATUS_BAD_CASTLING_RIGHTS:
                board.castling_rights = board.clean_castling_rights()
                fen = " ".join(board.fen().split()[:4])
        except ValueError:
            return "bad_fen"
        if not board.is_valid():
            return "bad_fen"
        try:
            legal = board.is_legal(chess.Move.from_uci(moves[0]))
        except ValueError:
            legal = False
        if not legal:
            return "illegal_move"

    return PositionEval(fen=fen, depth=deepest["depth"], knodes=deepest["knodes"], white_cp=cp, white_mate=mate, best_move=moves[0])


def iter_evals(path: Path, config: DataConfig, stats: EvalStats | None = None, validate: bool = True) -> Iterator[PositionEval]:
    """The positions of lichess_db_eval.jsonl(.zst), one per line, in file order. Rejected lines are counted in stats under their reason."""
    stats = stats if stats is not None else EvalStats()
    with open_text(path) as text:
        for line in text:
            if not line.strip():
                continue
            stats.seen += 1
            result = parse_eval_line(line, config.min_eval_depth, validate)
            if isinstance(result, str):
                stats.rejected[result] += 1
                continue
            stats.kept += 1
            yield result
