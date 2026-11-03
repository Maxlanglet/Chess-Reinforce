import time
from dataclasses import dataclass
from pathlib import Path

import torch
from loguru import logger

from chess_reinforce.algorithms.reinforce import compute_returns, normalize_advantages, reinforce_loss
from chess_reinforce.training.rollout import Rollout, collect_games
from chess_reinforce.training.session import (
    TrainingSession,
    create_session,
    evaluate,
    log_metrics,
    save_checkpoint,
)
from chess_reinforce.training.training_config import TrainConfig

MODEL_NAME = "policy"


@dataclass(frozen=True)
class IterationStats:
    wins: int
    draws: int
    losses: int
    unfinished: int
    mean_game_length: float
    num_positions: int
    skipped: bool
    loss: float | None
    entropy: float | None
    grad_norm: float | None
    learn_seconds: float
    play_seconds: float

    def as_metrics(self) -> dict[str, float]:
        metrics = {
            "train/wins": float(self.wins),
            "train/draws": float(self.draws),
            "train/losses": float(self.losses),
            "train/unfinished": float(self.unfinished),
            "train/decisive_games": float(self.wins + self.losses),
            "train/game_length": self.mean_game_length,
            "train/positions": float(self.num_positions),
            "train/skipped": float(self.skipped),
            "time/play_seconds": self.play_seconds,
            "time/learn_seconds": self.learn_seconds,
        }
        if self.loss is not None and self.entropy is not None and self.grad_norm is not None:
            metrics |= {
                "train/loss": self.loss,
                "train/entropy": self.entropy,
                "train/grad_norm": self.grad_norm,
            }
        return metrics


def setup(config: TrainConfig) -> TrainingSession:

    return create_session(config, MODEL_NAME)


def reinforce_returns(rollout: Rollout, gamma: float) -> torch.Tensor:
    returns = [value for z, length in zip(rollout.outcomes, rollout.lengths, strict=True) for value in compute_returns(length, z, gamma)]

    return torch.tensor(returns, dtype=torch.float32, device=rollout.states.device)


def run_iteration(iteration: int, session: TrainingSession, config: TrainConfig) -> IterationStats:

    start = time.perf_counter()

    rollout = collect_games(session.network, iteration=iteration, config=config, device=session.device)

    play_seconds = time.perf_counter() - start

    advantages = normalize_advantages(reinforce_returns(rollout, config.gamma))
    skipped = bool(advantages.abs().max() == 0)
    loss_value = entropy_value = grad_norm = None
    if not skipped:
        loss, entropy = reinforce_loss(
            session.network,
            rollout.states,
            rollout.masks,
            rollout.actions,
            advantages,
            config.entropy_coef,
        )

        session.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(session.network.parameters(), config.max_grad_norm)
        session.optimizer.step()
        loss_value, entropy_value = loss.item(), entropy.item()

    learn_seconds = time.perf_counter() - start - play_seconds

    return IterationStats(
        wins=rollout.wins,
        draws=rollout.draws,
        losses=rollout.losses,
        unfinished=rollout.unfinished,
        mean_game_length=rollout.total_plies / config.games_per_iteration,
        num_positions=rollout.num_positions,
        skipped=skipped,
        loss=loss_value,
        entropy=entropy_value,
        grad_norm=grad_norm,
        learn_seconds=learn_seconds,
        play_seconds=play_seconds,
    )


def train(config: TrainConfig) -> Path:
    session = setup(config)
    iterations_done = 0
    try:
        training_start = time.perf_counter()
        for iteration in range(config.iterations):
            stats = run_iteration(iteration, session, config)
            iterations_done = iteration + 1
            games_played = iterations_done * config.games_per_iteration
            log_metrics(session.writer, stats.as_metrics(), games_played)
            if iteration % config.log_every == 0:
                elapsed = time.perf_counter() - training_start
                remaining = elapsed / iterations_done * (config.iterations - iterations_done)
                logger.info(
                    "iter {:>4}/{} | W/D/L/T {}/{}/{}/{} | len {:>5.1f} | {} | eta {:.0f} min",
                    iteration,
                    config.iterations,
                    stats.wins,
                    stats.draws,
                    stats.losses,
                    stats.unfinished,
                    stats.mean_game_length,
                    "skipped" if stats.skipped else f"loss {stats.loss:+.3f} ent {stats.entropy:.2f}",
                    remaining / 60,
                )
            if iteration % config.eval_every == 0:
                metrics = evaluate(iteration, session, config, step=games_played)
                log_metrics(session.writer, metrics, games_played)
                logger.info(
                    "eval @ {} | score {:.1%} | W/D/L/T {:.0f}/{:.0f}/{:.0f}/{:.0f}",
                    iteration,
                    metrics["eval/score"],
                    metrics["eval/wins"],
                    metrics["eval/draws"],
                    metrics["eval/losses"],
                    metrics["eval/unfinished"],
                )
            if iterations_done % config.checkpoint_every == 0:
                save_checkpoint(session, iterations_done)
        final_step = config.iterations * config.games_per_iteration
        final = evaluate(config.iterations, session, config, step=final_step)
        log_metrics(session.writer, final, final_step)
        logger.info("final eval | score {:.1%}", final["eval/score"])
    finally:
        save_checkpoint(session, iterations_done)
        session.writer.close()
    return session.run_dir
