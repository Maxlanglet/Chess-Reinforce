"""Self-play in worker processes: each worker owns a copy of the network and plays its share of the games, batched."""

import multiprocessing
import signal
from concurrent.futures import ProcessPoolExecutor
from types import TracebackType
from typing import Any

import torch

from chess_reinforce.algorithms.evaluator import NetworkEvaluator
from chess_reinforce.algorithms.mcts import MCTS
from chess_reinforce.algorithms.mcts_config import MCTSConfig
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.training.alphazero_config import AlphaZeroConfig, SelfPlayGamesConfig
from chess_reinforce.training.self_play_mcts import SelfPlayGame, play_self_play_games

_network: AlphaZeroNetwork | None = None  # one per worker process, built once by the initializer


def _init_worker(network_config: dict[str, Any], device: str) -> None:
    global _network
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the main process, which shuts the pool down
    torch.set_num_threads(1)  # several workers x 12 torch threads each would fight over 6 cores
    _network = AlphaZeroNetwork(**network_config).to(device).eval()


def _play_games(state: dict[str, torch.Tensor], mcts: MCTSConfig, seeds: list[int], settings: SelfPlayGamesConfig) -> tuple[list[SelfPlayGame], int, int]:
    """Runs inside a worker: one game per seed, all batched together."""
    assert _network is not None, "_init_worker did not run"
    _network.load_state_dict(state)
    evaluator = NetworkEvaluator(_network)
    games = play_self_play_games(
        [MCTS(evaluator, mcts, seed=seed) for seed in seeds],
        evaluator,
        settings.max_plies,
        settings.sampling_plies,
        q_weight=settings.q_weight,
        truncation_scale=settings.truncation_scale,
    )

    return games, evaluator.calls, evaluator.boards


class SelfPlayPool:
    """Worker processes that live for the whole run: starting one costs seconds (importing torch, initialising CUDA)."""

    def __init__(self, config: AlphaZeroConfig, device: torch.device) -> None:
        self._config = config
        self._workers = config.self_play.workers
        self._executor = ProcessPoolExecutor(
            max_workers=self._workers,
            mp_context=multiprocessing.get_context("spawn"),  # fork would copy the parent's CUDA state, which breaks CUDA
            initializer=_init_worker,
            initargs=(config.network.model_dump(), str(device)),
        )

    def play(self, network: AlphaZeroNetwork, seeds: list[int]) -> tuple[list[SelfPlayGame], float]:
        """One game per seed, in the order of the seeds, and the mean batch size over all workers."""
        state = {name: tensor.cpu() for name, tensor in network.state_dict().items()}  # CPU tensors pickle safely
        shares = [list(range(worker, len(seeds), self._workers)) for worker in range(self._workers)]
        futures = [self._executor.submit(_play_games, state, self._config.mcts, [seeds[i] for i in share], self._config.self_play) for share in shares]

        games: list[SelfPlayGame | None] = [None] * len(seeds)
        calls = boards = 0
        for share, future in zip(shares, futures, strict=True):
            played, worker_calls, worker_boards = future.result()  # waits; re-raises a worker's exception here
            for index, game in zip(share, played, strict=True):
                games[index] = game
            calls += worker_calls
            boards += worker_boards
        return games, boards / calls  # type: ignore[return-value]  # every slot is filled

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> "SelfPlayPool":
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None) -> None:
        self.close()
