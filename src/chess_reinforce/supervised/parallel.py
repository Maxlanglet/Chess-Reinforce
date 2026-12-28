"""Parse a Lichess PGN file with several processes: one reader splits the text, workers parse the games that pass."""

import io
import multiprocessing
import re
import signal
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from itertools import batched
from pathlib import Path
from typing import TextIO

import chess.pgn

from chess_reinforce.supervised.config import DataConfig
from chess_reinforce.supervised.sources import FilterStats, _HeaderFilter, has_evals, open_text, reject_headers, reject_moves

TAG = re.compile(r'\[(\w+) "(.*)"\]')


def iter_game_texts(text: TextIO) -> Iterator[tuple[dict[str, str], str]]:
    """(headers, full game text) per game, without parsing moves. A header line after movetext starts the next game."""
    headers: dict[str, str] = {}
    lines: list[str] = []
    in_moves = False
    for line in text:
        if line.startswith("["):
            if in_moves:
                yield headers, "".join(lines)
                headers, lines, in_moves = {}, [], False
            if match := TAG.match(line):
                headers[match[1]] = match[2]
        elif line.strip():
            in_moves = True
        lines.append(line)
    if lines:
        yield headers, "".join(lines)


def prefiltered(text: TextIO, config: DataConfig, stats: FilterStats, limit: int | None) -> Iterator[str]:
    """In the reader: the texts of the games whose headers pass; the others are only counted."""
    for headers, game_text in iter_game_texts(text):
        if limit is not None and stats.seen >= limit:
            return
        stats.seen += 1
        if reason := reject_headers(headers, config):
            stats.rejected[reason] += 1
            continue
        yield game_text


def _parse_chunk[T](texts: tuple[str, ...], config: DataConfig, fn: Callable[[chess.pgn.Game], T]) -> tuple[list[T], Counter[str], int]:
    """In a worker: parse, apply the move checks, run fn on the games that are kept."""
    results: list[T] = []
    rejected: Counter[str] = Counter()
    with_evals = 0
    for game_text in texts:
        game = chess.pgn.read_game(io.StringIO(game_text), Visitor=lambda: _HeaderFilter(config))
        assert game is not None
        if reason := reject_moves(game, config):
            rejected[reason] += 1
            continue
        with_evals += has_evals(game)
        results.append(fn(game))
    return results, rejected, with_evals


def _ignore_sigint() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the main process


def map_filtered_games[T](
    path: Path,
    config: DataConfig,
    fn: Callable[[chess.pgn.Game], T],
    workers: int,
    stats: FilterStats | None = None,
    chunk_size: int = 500,
    limit: int | None = None,
) -> Iterator[T]:
    """fn(game) for every game that passes the filters, in file order, computed in worker processes.
    fn must be a module-level function (it is pickled by name). Same games and counts as iter_filtered_games."""
    stats = stats if stats is not None else FilterStats()
    pending: deque[Future[tuple[list[T], Counter[str], int]]] = deque()

    def collect() -> list[T]:
        results, rejected, with_evals = pending.popleft().result()  # oldest first: file order; re-raises a worker's error
        stats.rejected += rejected
        stats.kept += len(results)
        stats.kept_with_evals += with_evals
        return results

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_ignore_sigint) as executor, open_text(path) as text:
        for chunk in batched(prefiltered(text, config, stats, limit), chunk_size, strict=False):  # the last chunk is usually shorter
            pending.append(executor.submit(_parse_chunk, chunk, config, fn))
            if len(pending) >= 2 * workers:  # backpressure: the reader waits instead of filling memory
                yield from collect()
        while pending:
            yield from collect()
