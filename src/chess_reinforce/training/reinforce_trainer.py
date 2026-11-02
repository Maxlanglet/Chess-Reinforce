import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import chess
import numpy as np
import torch
from loguru import logger
from torch.utils.tensorboard import SummaryWriter

from chess_reinforce.agents.policy_agent import PolicyAgent
from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.algorithms.reinforce import (
    agent_positions,
    compute_returns,
    normalize_advantages,
    outcome_for_agent,
    reinforce_loss,
)
from chess_reinforce.evaluation.match import play_match
from chess_reinforce.game import play_game
from chess_reinforce.models.policy_network import PolicyNetwork
from chess_reinforce.training.training_config import TrainConfig

EVAL_SEED_OFFSET = 1_000_000  # keeps evaluation seeds separate from training seeds


@dataclass
class TrainingSession:
    run_dir: Path
    device: torch.device
    network: PolicyNetwork
    optimizer: torch.optim.Optimizer
    writer: SummaryWriter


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
    learn_seconds: float | None
    play_seconds: float | None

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


def save_checkpoint(session: TrainingSession, iteration: int) -> Path:
    path = session.run_dir / f"checkpoint_{iteration:04d}.pt"
    torch.save(
        {
            "iteration": iteration,
            "network": session.network.state_dict(),
            "optimizer": session.optimizer.state_dict(),
        },
        path,
    )
    return path


def setup(config: TrainConfig) -> TrainingSession:

    run_dir = config.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)

    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network = PolicyNetwork(channels=config.channels, num_layers=config.num_layers).to(device)
    optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
    writer = SummaryWriter(log_dir=run_dir)
    writer.add_text("config", f"```json\n{config.model_dump_json(indent=2)}\n```")

    (run_dir / "config.json").write_text(config.model_dump_json(indent=2))

    return TrainingSession(
        run_dir,
        device,
        network,
        optimizer,
        writer,
    )


def run_iteration(iteration: int, session: TrainingSession, config: TrainConfig) -> IterationStats:
    all_states, all_masks, all_actions, all_returns = [], [], [], []
    wins = draws = losses = unfinished = total_plies = 0

    start = time.perf_counter()

    for game_number in range(config.games_per_iteration):
        agent_color = chess.WHITE if game_number % 2 == 0 else chess.BLACK

        seed = iteration * config.games_per_iteration + game_number  # unique and reproducable
        agent = PolicyAgent(network=session.network, greedy=False, seed=seed)
        opponent = RandomAgent(seed)
        white, black = (agent, opponent) if agent_color == chess.WHITE else (opponent, agent)
        record = play_game(white, black, max_plies=config.max_plies)

        # Turning the game into data
        z = outcome_for_agent(record, agent_color)
        if record.truncated:
            unfinished += 1
        elif z > 0:
            wins += 1
        elif z < 0:
            losses += 1
        else:
            draws += 1

        total_plies += record.num_plies

        states, masks, actions = agent_positions(record, agent_color)
        all_returns.extend(compute_returns(len(actions), z, config.gamma))
        all_states.append(states)
        all_masks.append(masks)
        all_actions.append(actions)

    play_seconds = time.perf_counter() - start

    # Stacking into a batch on the device
    device = session.device
    batch_states = torch.from_numpy(np.concatenate(all_states)).to(device)
    batch_masks = torch.from_numpy(np.concatenate(all_masks)).to(device)
    batch_actions = torch.from_numpy(np.concatenate(all_actions)).to(device)
    batch_returns = torch.tensor(all_returns, dtype=torch.float32, device=device)

    advantages = normalize_advantages(batch_returns)
    skipped = bool(advantages.abs().max() == 0)
    loss_value = entropy_value = grad_norm = None
    if not skipped:
        loss, entropy = reinforce_loss(
            session.network,
            batch_states,
            batch_masks,
            batch_actions,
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
        wins=wins,
        draws=draws,
        losses=losses,
        unfinished=unfinished,
        mean_game_length=total_plies / config.games_per_iteration,
        num_positions=len(all_returns),
        skipped=skipped,
        loss=loss_value,
        entropy=entropy_value,
        grad_norm=grad_norm,
        learn_seconds=learn_seconds,
        play_seconds=play_seconds,
    )


def log_metrics(writer: SummaryWriter, metrics: dict[str, float], step: int) -> None:
    for name, value in metrics.items():
        writer.add_scalar(name, value, step)


def evaluate(iteration: int, session: TrainingSession, config: TrainConfig) -> dict[str, float]:

    seed = EVAL_SEED_OFFSET + iteration
    agent = PolicyAgent(session.network, greedy=True, seed=seed)
    result, _ = play_match(agent, RandomAgent(seed), config.eval_pairs, config.max_plies)

    return {
        "eval/score": result.score,
        "eval/wins": float(result.wins),
        "eval/draws": float(result.draws),
        "eval/losses": float(result.losses),
        "eval/unfinished": float(result.unfinished),
    }


def train(config: TrainConfig) -> Path:
    session = setup(config)
    iteration = 0
    try:
        training_start = time.perf_counter()
        for iteration in range(config.iterations):
            stats = run_iteration(iteration, session, config)
            log_metrics(session.writer, stats.as_metrics(), iteration)

            if iteration % config.log_every == 0:
                elapsed = time.perf_counter() - training_start
                remaining = elapsed / (iteration + 1) * (config.iterations - iteration - 1)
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
                metrics = evaluate(iteration, session, config)
                log_metrics(session.writer, metrics, iteration)
                logger.info(
                    "eval @ {} | score {:.1%} | W/D/L/T {:.0f}/{:.0f}/{:.0f}/{:.0f}",
                    iteration,
                    metrics["eval/score"],
                    metrics["eval/wins"],
                    metrics["eval/draws"],
                    metrics["eval/losses"],
                    metrics["eval/unfinished"],
                )

            if (iteration + 1) % config.checkpoint_every == 0:
                save_checkpoint(session, iteration)

        final = evaluate(config.iterations, session, config)
        log_metrics(session.writer, final, config.iterations)
    finally:
        save_checkpoint(session, iteration)
        session.writer.close()
    return session.run_dir
