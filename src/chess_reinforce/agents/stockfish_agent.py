import shutil
from pathlib import Path
from types import TracebackType
from typing import Self

import chess
import chess.engine

from chess_reinforce.config import get_settings

DEFAULT_TIME_PER_MOVE = 0.1  # seconds; UCI_Elo depends on it, so keep it fixed across all ladder runs


class StockfishAgent:
    def __init__(self, elo: int, time_limit: float = DEFAULT_TIME_PER_MOVE, path: Path | None = None) -> None:
        binary = shutil.which(path or get_settings().stockfish_path)
        if binary is None:
            raise FileNotFoundError("Stockfish binary not found (set CHESS_STOCKFISH_PATH)")
        self._elo = elo
        self._time_limit = chess.engine.Limit(time=time_limit)
        self._engine = chess.engine.SimpleEngine.popen_uci(binary)
        try:
            option = self._engine.options["UCI_Elo"]
            if not option.min <= elo <= option.max:
                raise ValueError(f"UCI_Elo must be in [{option.min}, {option.max}], got {elo}")
            self._engine.configure({"UCI_LimitStrength": True, "UCI_Elo": self._elo, "Threads": 1, "Hash": 16})

        except BaseException:
            self.close()
            raise

    def select_action(self, board: chess.Board) -> chess.Move:
        result = self._engine.play(board, self._time_limit)

        if result.move is None:
            raise RuntimeError(f"Stockfish returned no move for {board.fen()}")

        return result.move

    def close(self) -> None:
        try:
            self._engine.quit()
        except (chess.engine.EngineError, TimeoutError):
            pass
        finally:
            self._engine.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
