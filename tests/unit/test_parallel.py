from pathlib import Path

import chess
import pytest

from chess_reinforce.supervised.config import DataConfig
from chess_reinforce.supervised.parallel import iter_game_texts, map_filtered_games
from chess_reinforce.supervised.sources import FilterStats, iter_filtered_games, iter_games, open_text

SAMPLE_GAMES = Path(__file__).parent.parent / "fixtures" / "sample_games.pgn"


def plies(game: chess.pgn.Game) -> int:  # module level: workers receive it by name
    return sum(1 for _ in game.mainline_moves())


def test_header_split_matches_python_chess():
    with open_text(SAMPLE_GAMES) as text:
        split = [headers for headers, _ in iter_game_texts(text)]
    assert all(ours.items() <= dict(game.headers).items() for ours, game in zip(split, iter_games(SAMPLE_GAMES), strict=True))


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("chunk_size", [1, 2, 100])
def test_parallel_gives_the_same_games_and_counts(workers, chunk_size):
    serial = FilterStats()
    expected = [plies(game) for game in iter_filtered_games(SAMPLE_GAMES, DataConfig(), serial)]
    parallel = FilterStats()
    assert list(map_filtered_games(SAMPLE_GAMES, DataConfig(), plies, workers, parallel, chunk_size)) == expected
    assert parallel == serial
