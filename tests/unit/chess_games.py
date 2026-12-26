"""Games shared by the S3 tests: the fixture's playable games and a few built by hand."""

from pathlib import Path

import chess
import chess.pgn

from chess_reinforce.supervised.sources import iter_games

SAMPLE_GAMES = Path(__file__).parent.parent / "fixtures" / "sample_games.pgn"
FIXTURE = {game.headers["Site"].rsplit("/", 1)[-1]: game for game in iter_games(SAMPLE_GAMES)}
SPECIAL_MOVES = "e2e4 d7d5 e4e5 f7f5 e5f6 b8c6 f6g7 e8f7 g7h8n f7e6 g1f3 a7a5 f1e2 a5a4 e1g1"  # en passant, underpromotion with capture, castling
REPETITION = "g1f3 g8f6 f3g1 f6g8 g1f3"  # ply 4 is the starting position again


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
