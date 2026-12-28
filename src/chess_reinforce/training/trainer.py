import copy
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from torch.utils.tensorboard import SummaryWriter

from chess_reinforce.algorithms.evaluator import NetworkEvaluator
from chess_reinforce.algorithms.mcts import MCTS
from chess_reinforce.game import GameRecord, record_to_pgn
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.training.alphazero_config import AlphaZeroConfig, save_run_config
from chess_reinforce.training.gating import EvaluationReport, evaluate_candidate, save_eval_games, should_promote
from chess_reinforce.training.learner import Learner
from chess_reinforce.training.replay_buffer import BatchSource, MixedBatchSource, ReplayBuffer
from chess_reinforce.training.self_play_mcts import SelfPlayGame, play_self_play_games
from chess_reinforce.training.self_play_workers import SelfPlayPool
from chess_reinforce.training.session import log_metrics, make_run_dir

MODEL_NAME = "alpha_zero"
ENDINGS = (
    "checkmate",
    "stalemate",
    "insufficient_material",
    "threefold_repetition",
    "fifty_moves",
    "fivefold_repetition",
    "seventyfive_moves",
    "max_plies",
)  # logged even when 0: TensorBoard leaves gaps for missing keys

SELF_PLAY_STREAM = 0
EVAL_STREAM = 1


class TrainerError(Exception):
    pass


@dataclass(frozen=True)
class SelfPlayStats:
    games: int
    white_wins: int
    black_wins: int
    draws: int
    unfinished: int
    plies: int
    seconds: float
    terminations: dict[str, int]

    @classmethod
    def from_records(cls, records: list[GameRecord], seconds: float) -> "SelfPlayStats":
        results = Counter(record.result for record in records)
        return cls(
            games=len(records),
            white_wins=results["1-0"],
            black_wins=results["0-1"],
            draws=results["1/2-1/2"],
            unfinished=results["*"],
            plies=sum(record.num_plies for record in records),
            seconds=seconds,
            terminations=dict(Counter(record.termination for record in records)),
        )

    @property
    def draw_rate(self) -> float:
        return self.draws / self.games

    @property
    def zero_z_rate(self) -> float:
        """Share of games whose positions all get z = 0: draws and truncated games."""
        return (self.draws + self.unfinished) / self.games

    def as_metrics(self) -> dict[str, float]:
        metrics = {
            "self_play/white_wins": float(self.white_wins),
            "self_play/black_wins": float(self.black_wins),
            "self_play/draws": float(self.draws),
            "self_play/unfinished": float(self.unfinished),
            "self_play/draw_rate": self.draw_rate,
            "self_play/unscored_rate": self.zero_z_rate,
            "self_play/game_length": self.plies / self.games,
            "time/self_play_seconds": self.seconds,
            "time/plies_per_second": self.plies / self.seconds if self.seconds > 0 else 0.0,
        }
        reasons = ENDINGS + tuple(reason for reason in self.terminations if reason not in ENDINGS)
        metrics |= {f"self_play/end/{reason}": float(self.terminations.get(reason, 0)) for reason in reasons}
        return metrics


def game_seed(run_seed: int, iteration: int, game: int, stream: int = SELF_PLAY_STREAM) -> int:
    """Independent, reproducible seed per game; run_seed * 1000 + game would collide across runs."""
    return int(np.random.SeedSequence([run_seed, stream, iteration, game]).generate_state(1)[0])


def build_network(config: AlphaZeroConfig, device: torch.device) -> AlphaZeroNetwork:
    torch.manual_seed(config.seed)  # before building: the initial weights are random
    network = AlphaZeroNetwork(**config.network.model_dump()).to(device)
    if config.init_checkpoint is not None:
        state = torch.load(config.init_checkpoint, map_location=device, weights_only=True)
        if state.get("model") != MODEL_NAME:
            raise TrainerError(f"{config.init_checkpoint} holds a {state.get('model')!r} network, expected {MODEL_NAME!r}")
        network.load_state_dict(state["network"])
    return network


def save_checkpoint(run_dir: Path, network: AlphaZeroNetwork, learner: Learner, config: AlphaZeroConfig, iterations_done: int) -> Path:
    path = run_dir / f"checkpoint_{iterations_done:04d}.pt"
    torch.save(
        {
            "iteration": iterations_done,
            "model": MODEL_NAME,
            "network_config": config.network.model_dump(),
            "network": network.state_dict(),
            "optimizer": learner.optimizer.state_dict(),
            "scheduler": learner.scheduler.state_dict(),
            "steps_done": learner.steps_done,
        },
        path,
    )
    return path


def save_best(run_dir: Path, best: AlphaZeroNetwork, config: AlphaZeroConfig, best_iteration: int) -> Path:
    path = run_dir / "best.pt"
    torch.save(
        {
            "iteration": best_iteration,
            "model": MODEL_NAME,
            "network_config": config.network.model_dump(),
            "network": best.state_dict(),
        },
        path,
    )
    return path


def run_self_play(network: AlphaZeroNetwork, config: AlphaZeroConfig, iteration: int, pool: SelfPlayPool | None = None) -> tuple[list[SelfPlayGame], float]:
    """The games, and the mean number of boards per network call: below games_per_iteration once games start to finish."""
    seeds = [game_seed(config.seed, iteration, index) for index in range(config.self_play.games_per_iteration)]
    if pool is not None:
        return pool.play(network, seeds)

    network.eval()
    evaluator = NetworkEvaluator(network)
    searches = [MCTS(evaluator, config.mcts, seed=seed) for seed in seeds]
    games = play_self_play_games(
        searches,
        evaluator,
        config.self_play.max_plies,
        config.self_play.sampling_plies,
        q_weight=config.self_play.q_weight,
        truncation_scale=config.self_play.truncation_scale,
    )

    return games, evaluator.boards / evaluator.calls


def format_duration(seconds: float) -> str:
    """'45s', '12m05s', '3h07m', '1d 13h'."""
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h{minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h"


def describe_time(iteration_seconds: float, elapsed: float, iterations_done: int, total: int) -> str:
    """Remaining time from the average iteration so far, earlier evaluations included."""
    remaining = elapsed / iterations_done * (total - iterations_done)
    finish = datetime.now() + timedelta(seconds=remaining)
    return f"took {format_duration(iteration_seconds)} | eta {format_duration(remaining)} (~{finish:%a %H:%M})"


def save_games(path: Path, games: list[SelfPlayGame], iteration: int) -> None:
    with path.open("w") as file:
        for index, game in enumerate(games):
            pgn = record_to_pgn(game.record, white="self-play", black="self-play")
            pgn.headers.update(Event=f"self-play iteration {iteration}", Round=str(index + 1), Ending=game.record.termination)
            print(pgn, file=file, end="\n\n")


def describe(iteration: int, config: AlphaZeroConfig, stats: SelfPlayStats, metrics: dict[str, float]) -> str:
    line = (
        f"iter {iteration:>4}/{config.iterations} | W/D/B/T {stats.white_wins}/{stats.draws}/{stats.black_wins}/{stats.unfinished}"
        f" | draws {stats.draw_rate:.0%} | len {stats.plies / stats.games:>5.1f} | batch {metrics['self_play/mean_batch_size']:>4.1f}"
        f" | buffer {int(metrics['buffer/size'])}"
    )
    if "learn/policy_kl" not in metrics:
        return line + " | filling buffer"
    return (
        line
        + f" | kl {metrics['learn/policy_kl']:.3f} | top1 {metrics['learn/policy_top1']:.0%} | vloss {metrics['learn/value_loss']:.3f}"
        + f" | lr {metrics['learn/learning_rate']:.1e} | replay {metrics['buffer/replay_ratio']:.1f}"
    )


def build_batch_source(config: AlphaZeroConfig, buffer: ReplayBuffer) -> BatchSource:
    """The learner's data: the replay buffer alone, or mixed with supervised positions during fine-tuning."""
    mix = config.supervised_mix
    if mix is None:
        return buffer

    from chess_reinforce.supervised.dataset import PositionDataset  # heavy imports only when a mix is configured

    dataset = PositionDataset(mix.directory, mix.split, smoothing=mix.smoothing)
    logger.info("supervised mix: {:.0%} of every batch from {} ({} records)", mix.fraction, mix.directory, len(dataset))
    return MixedBatchSource(buffer, dataset, mix.fraction)


def run_iteration(
    iteration: int,
    player: AlphaZeroNetwork,
    learner: Learner,
    buffer: ReplayBuffer,
    rng: np.random.Generator,
    config: AlphaZeroConfig,
    run_dir: Path,
    pool: SelfPlayPool | None,
    batch_source: BatchSource | None = None,
) -> tuple[SelfPlayStats, dict[str, float]]:
    start = time.perf_counter()
    games, mean_batch_size = run_self_play(player, config, iteration, pool)
    stats = SelfPlayStats.from_records([game.record for game in games], time.perf_counter() - start)

    new_samples = sum(len(game.samples) for game in games)
    for game in games:
        buffer.extend(game.samples)
    save_games(run_dir / "games" / f"iteration_{iteration + 1:04d}.pgn", games, iteration + 1)

    metrics = stats.as_metrics() | {
        "self_play/mean_batch_size": mean_batch_size,
        "buffer/size": float(len(buffer)),
        "buffer/total_added": float(buffer.total_added),
    }
    if len(buffer) < config.buffer.min_size:
        return stats, metrics

    start = time.perf_counter()
    diagnostics = learner.train_step(batch_source if batch_source is not None else buffer, config.steps_per_iteration, rng)
    metrics |= {f"learn/{name}": value for name, value in diagnostics.items()}
    metrics |= {
        "learn/steps_done": float(learner.steps_done),
        "buffer/replay_ratio": config.steps_per_iteration * config.learner.batch_size / new_samples,
        "time/learn_seconds": time.perf_counter() - start,
    }
    return stats, metrics


def train(config: AlphaZeroConfig, source: Path, device: torch.device | None = None) -> Path:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = make_run_dir(config.output_dir)
    save_run_config(config, source, run_dir)
    (run_dir / "games").mkdir()

    network = build_network(config, device)
    best = copy.deepcopy(network).eval()
    anchor = copy.deepcopy(network).eval()  # the iteration-0 weights, never updated: drift shows up as a falling score against it
    best_iteration, promotions, passes_in_row = 0, 0, 0
    save_best(run_dir, best, config, best_iteration)

    learner = Learner(network, config.learner, config.total_steps, device)
    buffer = ReplayBuffer(config.buffer.capacity)
    batch_source = build_batch_source(config, buffer)
    rng = np.random.default_rng(config.seed)
    writer = SummaryWriter(log_dir=run_dir)
    writer.add_text("config", f"```json\n{config.model_dump_json(indent=2)}\n```")
    logger.info("run {} on {}", run_dir, device)

    iterations_done = 0
    training_start = time.perf_counter()
    try:
        with SelfPlayPool(config, device) if config.self_play.workers > 1 else nullcontext() as pool:
            for iteration in range(config.iterations):
                iteration_start = time.perf_counter()
                player = best if config.evaluation.gating else network
                stats, metrics = run_iteration(iteration, player, learner, buffer, rng, config, run_dir, pool, batch_source)
                iterations_done = iteration + 1
                now = time.perf_counter()
                timing = describe_time(now - iteration_start, now - training_start, iterations_done, config.iterations)
                logger.info("{} | {}", describe(iterations_done, config, stats, metrics), timing)

                if learner.steps_done > 0 and iterations_done % config.evaluation.every == 0:
                    report, gate_passed = run_evaluation(iterations_done, network, best, anchor, config, run_dir)
                    passes_in_row = passes_in_row + 1 if gate_passed else 0
                    promoted_now = gate_passed and passes_in_row >= config.evaluation.consecutive_passes
                    if promoted_now:
                        best.load_state_dict(network.state_dict())
                        best_iteration, promotions, passes_in_row = iterations_done, promotions + 1, 0
                        save_best(run_dir, best, config, best_iteration)
                    metrics |= report.as_metrics() | {"eval/promoted": float(promoted_now), "eval/passes_in_row": float(passes_in_row)}
                    logger.info(describe_eval(iterations_done, report, gate_passed, passes_in_row, promoted_now, best_iteration))

                metrics |= {
                    "eval/best_iteration": float(best_iteration),
                    "eval/promotions": float(promotions),
                    "time/iteration_seconds": time.perf_counter() - iteration_start,  # evaluation included
                }
                log_metrics(writer, metrics, iterations_done)
                if iterations_done % config.checkpoint_every == 0:
                    save_checkpoint(run_dir, network, learner, config, iterations_done)
    finally:
        save_checkpoint(run_dir, network, learner, config, iterations_done)  # also after Ctrl+C or a crash
        writer.close()
    return run_dir


def run_evaluation(iterations_done: int, candidate: AlphaZeroNetwork, best: AlphaZeroNetwork, anchor: AlphaZeroNetwork, config: AlphaZeroConfig, run_dir: Path) -> tuple[EvaluationReport, bool]:
    """Returns the report and whether the candidate passed the gate (vs best and vs anchor); promotion itself is decided by the caller."""
    seed = game_seed(config.seed, iterations_done, 0, stream=EVAL_STREAM)
    report = evaluate_candidate(candidate, best, config, seed, anchor)
    save_eval_games(run_dir / "games" / f"eval_{iterations_done:04d}.pgn", report.games)
    passed = not config.evaluation.gating or should_promote(report.gate, config.evaluation.gate_threshold, report.anchor, config.evaluation.anchor_threshold)
    return report, passed


def describe_eval(iterations_done: int, report: EvaluationReport, gate_passed: bool, passes_in_row: int, promoted: bool, best_iteration: int) -> str:
    gate = report.gate
    line = f"eval @ {iterations_done:>4} | vs best {gate.score:.0%} (W/D/L/T {gate.wins}/{gate.draws}/{gate.losses}/{gate.unfinished})"
    if report.anchor is not None:
        line += f" | vs anchor {report.anchor.score:.0%}"
    line += "".join(f" | {label} {result.score:.0%}" for label, result in report.baselines.items())
    line += f" | passed {passes_in_row}" if gate_passed and not promoted else ""
    line += " | PROMOTED" if promoted else f" | best stays iteration {best_iteration}"
    return line + f" | took {format_duration(report.seconds)}"
