"""Train an actor-critic network with PPO against RandomAgent."""

import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from loguru import logger
from torch.distributions import Categorical

from chess_reinforce.algorithms.ppo import compute_gae, ppo_loss
from chess_reinforce.algorithms.reinforce import normalize_advantages
from chess_reinforce.models.policy_network import mask_logits
from chess_reinforce.training.rollout import Rollout, collect_games
from chess_reinforce.training.session import (
    TrainingSession,
    create_session,
    evaluate,
    log_metrics,
    save_checkpoint,
)
from chess_reinforce.training.training_config import PPOConfig

MODEL_NAME = "actor_critic"


@dataclass(frozen=True)
class PPOIterationStats:
    wins: int
    draws: int
    losses: int
    unfinished: int
    mean_game_length: float
    num_positions: int
    play_seconds: float
    learn_seconds: float
    epochs_run: int = 0  # 0 means the update was skipped
    diagnostics: dict[str, float] = field(default_factory=dict)

    @property
    def skipped(self) -> bool:
        return self.epochs_run == 0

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
            "ppo/epochs": float(self.epochs_run),
        }
        metrics |= {f"ppo/{name}": value for name, value in self.diagnostics.items()}
        return metrics


def snapshot(session: TrainingSession, rollout: Rollout, config: PPOConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Old log-probs, advantages and returns for every position, computed once before learning."""
    with torch.no_grad():
        logits, values = session.network(rollout.states)
        old_log_probs = Categorical(logits=mask_logits(logits, rollout.masks)).log_prob(rollout.actions)

    advantages: list[float] = []
    returns: list[float] = []
    for z, game_values in zip(rollout.outcomes, torch.split(values, rollout.lengths), strict=True):
        rewards = [0.0] * (len(game_values) - 1) + [z]  # only the agent's last move is rewarded
        game_advantages, game_returns = compute_gae(rewards, game_values.tolist(), config.gamma, config.gae_lambda)
        advantages += game_advantages
        returns += game_returns

    device = rollout.states.device
    return old_log_probs, torch.tensor(advantages, device=device), torch.tensor(returns, device=device)


def learn(
    session: TrainingSession,
    rollout: Rollout,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    config: PPOConfig,
) -> tuple[dict[str, float], int]:
    """Several shuffled passes over the same positions; returns averaged diagnostics and epochs run."""
    history: list[dict[str, float]] = []
    epochs_run = 0
    for _ in range(config.ppo_epochs):
        epochs_run += 1
        order = torch.randperm(rollout.num_positions, device=rollout.states.device)
        epoch_kl: list[float] = []
        for start in range(0, rollout.num_positions, config.minibatch_size):
            idx = order[start : start + config.minibatch_size]
            loss, diagnostics = ppo_loss(
                session.network,
                rollout.states[idx],
                rollout.masks[idx],
                rollout.actions[idx],
                old_log_probs[idx],
                normalize_advantages(advantages[idx]),
                returns[idx],
                config.clip_epsilon,
                config.value_coef,
                config.entropy_coef,
            )
            session.optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(session.network.parameters(), config.max_grad_norm)
            session.optimizer.step()
            history.append(diagnostics | {"grad_norm": grad_norm.item()})
            epoch_kl.append(diagnostics["approx_kl"])
        if sum(epoch_kl) / len(epoch_kl) > config.target_kl:
            break

    averaged = {key: sum(step[key] for step in history) / len(history) for key in history[0]}
    return averaged, epochs_run


def run_iteration(iteration: int, session: TrainingSession, config: PPOConfig) -> PPOIterationStats:
    start = time.perf_counter()
    rollout = collect_games(session.network, iteration=iteration, config=config, device=session.device)
    play_seconds = time.perf_counter() - start

    diagnostics: dict[str, float] = {}
    epochs_run = 0
    if rollout.has_decisive_game:
        old_log_probs, advantages, returns = snapshot(session, rollout, config)
        diagnostics, epochs_run = learn(session, rollout, old_log_probs, advantages, returns, config)
    learn_seconds = time.perf_counter() - start - play_seconds

    return PPOIterationStats(
        wins=rollout.wins,
        draws=rollout.draws,
        losses=rollout.losses,
        unfinished=rollout.unfinished,
        mean_game_length=rollout.total_plies / rollout.num_games,
        num_positions=rollout.num_positions,
        play_seconds=play_seconds,
        learn_seconds=learn_seconds,
        epochs_run=epochs_run,
        diagnostics=diagnostics,
    )


def describe_update(stats: PPOIterationStats) -> str:
    if stats.skipped:
        return "skipped"
    d = stats.diagnostics
    return f"epochs {stats.epochs_run} | vloss {d['value_loss']:.3f} | ev {d['explained_variance']:+.2f} | kl {d['approx_kl']:+.4f} | clip {d['clip_fraction']:.2f} | ent {d['entropy']:.2f}"


def train(config: PPOConfig) -> Path:
    session = create_session(config, MODEL_NAME)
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
                    describe_update(stats),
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
