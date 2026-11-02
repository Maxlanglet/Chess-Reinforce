import chess
import pytest

from chess_reinforce.environment.chess_env import (
    ChessEnvironment,
    GameOverError,
    IllegalMoveError,
)


def play(env: ChessEnvironment, *ucis: str):
    result = None
    for uci in ucis:
        result = env.step(chess.Move.from_uci(uci))
    return result


@pytest.fixture
def env() -> ChessEnvironment:
    return ChessEnvironment()


def test_initial_position_has_20_legal_moves(env):
    assert len(env.get_legal_actions()) == 20


def test_step_applies_move(env):
    result = env.step(chess.Move.from_uci("e2e4"))
    assert result.observation.piece_at(chess.E4) == chess.Piece.from_symbol("P")
    assert result.observation.turn == chess.BLACK


def test_illegal_move_raises_and_leaves_state_unchanged(env):
    fen_before = env.get_observation().fen()
    with pytest.raises(IllegalMoveError):
        env.step(chess.Move.from_uci("e2e5"))
    assert env.get_observation().fen() == fen_before


def test_observation_is_a_copy(env):
    env.get_observation().push(chess.Move.from_uci("e2e4"))
    assert env.get_observation().fen() == chess.STARTING_FEN


def test_black_checkmate_rewards_mover(env):
    result = play(env, "f2f3", "e7e5", "g2g4", "d8h4")  # Fool's mate
    assert result.terminated and not result.truncated
    assert result.reward == 1.0
    assert result.info["outcome"].winner == chess.BLACK


def test_white_checkmate_rewards_mover(env):
    result = play(env, "e2e4", "e7e5", "f1c4", "b8c6", "d1h5", "g8f6", "h5f7")
    assert result.terminated
    assert result.reward == 1.0


def test_stalemate_is_a_draw(env):
    env.reset("7k/8/6K1/5Q2/8/8/8/8 w - - 0 1")
    result = env.step(chess.Move.from_uci("f5f7"))
    assert result.terminated
    assert result.reward == 0.0
    assert result.info["outcome"].termination == chess.Termination.STALEMATE


def test_threefold_repetition_ends_game(env):
    shuffle = ["g1f3", "g8f6", "f3g1", "f6g8"] * 3
    for uci in shuffle:
        result = env.step(chess.Move.from_uci(uci))
        if result.terminated:
            break
    assert result.reward == 0.0
    assert result.info["outcome"].termination == chess.Termination.THREEFOLD_REPETITION


def test_promotion_requires_piece(env):
    env.reset("8/4P3/8/8/8/8/k7/7K w - - 0 1")
    with pytest.raises(IllegalMoveError):
        env.step(chess.Move.from_uci("e7e8"))
    result = env.step(chess.Move.from_uci("e7e8q"))
    assert result.observation.piece_at(chess.E8) == chess.Piece.from_symbol("Q")


def test_kingside_castling(env):
    env.reset("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    result = env.step(chess.Move.from_uci("e1g1"))
    assert result.observation.piece_at(chess.G1) == chess.Piece.from_symbol("K")
    assert result.observation.piece_at(chess.F1) == chess.Piece.from_symbol("R")


def test_en_passant_removes_captured_pawn(env):
    env.reset("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    result = env.step(chess.Move.from_uci("e5d6"))
    assert result.observation.piece_at(chess.D5) is None


def test_truncation_after_max_plies():
    env = ChessEnvironment(max_plies=2)
    result = play(env, "e2e4", "e7e5")
    assert result.truncated and not result.terminated
    with pytest.raises(GameOverError):
        env.step(chess.Move.from_uci("d2d4"))


def test_invalid_max_plies():
    with pytest.raises(ValueError):
        ChessEnvironment(max_plies=0)
