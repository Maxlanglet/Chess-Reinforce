"""Supervised training on positions from human games: the Phase 9 Learner and loss, fed by PositionDataset."""

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from chess_reinforce.algorithms.alphazero_loss import alphazero_loss
from chess_reinforce.algorithms.ppo import explained_variance
from chess_reinforce.config_loading import save_run_config
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.supervised.config import SupervisedConfig
from chess_reinforce.supervised.dataset import PositionDataset
from chess_reinforce.training.learner import Learner, batch_to_tensor
from chess_reinforce.training.replay_buffer import Batch
from chess_reinforce.training.session import log_metrics, make_run_dir
from chess_reinforce.training.trainer import MODEL_NAME

TRAINING_STREAM = 0
VALIDATION_STREAM = 1  # the validation draw has its own random stream: changing val_positions leaves the training batches alone
MEAN_METRICS = ("policy_loss", "value_loss", "policy_top1")


@dataclass(frozen=True)
class ValidationSet:
    """The same positions at every validation, drawn once by weight like the training batches."""

    dataset: PositionDataset
    shards: np.ndarray
    rows: np.ndarray

    @classmethod
    def draw(cls, dataset: PositionDataset, positions: int, seed: int) -> "ValidationSet":
        shards, rows = dataset.sample_indices(positions, np.random.default_rng([seed, VALIDATION_STREAM]))
        return cls(dataset, shards, rows)

    def __len__(self) -> int:
        return len(self.rows)

    def batches(self, batch_size: int) -> Iterator[Batch]:
        for start in range(0, len(self), batch_size):
            end = start + batch_size
            yield self.dataset.batch(self.shards[start:end], self.rows[start:end])


@torch.no_grad()
def validate(network: nn.Module, validation: ValidationSet, batch_size: int, device: torch.device) -> dict[str, float]:
    """Means over every position, not over batches; explained variance over all of them at once (a ratio does not average)."""
    was_training = network.training
    network.eval()  # no_grad alone still lets batch norm update its running statistics

    sums = dict.fromkeys(MEAN_METRICS, 0.0)
    values, targets = [], []

    try:
        for batch in validation.batches(batch_size):
            planes, masks, pi, z = batch_to_tensor(batch, device)

            logits, value = network(planes)
            _, diagnostics = alphazero_loss(logits=logits, values=value, masks=masks, pi=pi, z=z)

            for name in MEAN_METRICS:
                sums[name] += diagnostics[name] * len(batch)
            values.append(value)
            targets.append(z)
    finally:
        network.train(was_training)

    metrics = {name: total / len(validation) for name, total in sums.items()}
    metrics["explained_variance"] = explained_variance(torch.cat(values), torch.cat(targets))

    return metrics


def build_network(config: SupervisedConfig, device: torch.device) -> AlphaZeroNetwork:
    torch.manual_seed(config.seed)  # before building: the initial weights are random
    return AlphaZeroNetwork(**config.network.model_dump()).to(device)


def save_checkpoint(run_dir: Path, network: AlphaZeroNetwork, learner: Learner, config: SupervisedConfig, epoch: float) -> Path:
    """Plays as policy:/mcts:<file> and warm-starts self-play (model and network_config); optimizer and scheduler for a resume."""
    path = run_dir / f"checkpoint_{learner.steps_done:06d}.pt"
    torch.save(
        {
            "model": MODEL_NAME,
            "network_config": config.network.model_dump(),
            "network": network.state_dict(),
            "optimizer": learner.optimizer.state_dict(),
            "scheduler": learner.scheduler.state_dict(),
            "steps_done": learner.steps_done,
            "epoch": epoch,
        },
        path,
    )
    return path


def describe(steps_done: int, total_steps: int, metrics: dict[str, float]) -> str:
    """One log line: training numbers are chunk averages, validation numbers are measured at the end of the chunk."""
    line = f"step {steps_done:>6}/{total_steps}"
    if "learn/policy_loss" not in metrics:
        line += " | before training"
    else:
        line += (
            f" | epoch {metrics['learn/epoch']:.2f} | lr {metrics['learn/learning_rate']:.1e}"
            f" | train top1 {metrics['learn/policy_top1']:.1%} ploss {metrics['learn/policy_loss']:.3f} vloss {metrics['learn/value_loss']:.3f}"
        )
    line += f" | val top1 {metrics['val/policy_top1']:.1%} ploss {metrics['val/policy_loss']:.3f} vloss {metrics['val/value_loss']:.3f} ev {metrics['val/explained_variance']:+.2f}"
    if "time/positions_per_second" in metrics:
        line += f" | {metrics['time/positions_per_second']:,.0f} pos/s"
    return line


def train(config: SupervisedConfig, source: Path, device: torch.device | None = None) -> Path:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = config.learner.batch_size

    # everything that can fail on a bad config or dataset, before the run directory exists
    train_set = PositionDataset(config.dataset_path, "train", smoothing=config.smoothing)
    validation = ValidationSet.draw(PositionDataset(config.dataset_path, "val"), config.val_positions, config.seed)
    total_steps = config.total_steps(len(train_set))
    network = build_network(config, device)
    learner = Learner(network, config.learner, total_steps, device)
    rng = np.random.default_rng([config.seed, TRAINING_STREAM])

    run_dir = make_run_dir(config.output_dir)
    save_run_config(config, source, run_dir)
    writer = SummaryWriter(log_dir=run_dir)
    writer.add_text("config", f"```json\n{config.model_dump_json(indent=2)}\n```")
    logger.info("run {} on {}: {:,} training records, {:,} steps of {} ({} epochs)", run_dir, device, len(train_set), total_steps, batch_size, config.epochs)

    def epoch() -> float:
        return learner.steps_done * batch_size / len(train_set)

    try:
        metrics = {f"val/{name}": value for name, value in validate(network, validation, batch_size, device).items()}
        log_metrics(writer, metrics, 0)
        logger.info(describe(0, total_steps, metrics))

        while learner.steps_done < total_steps:
            steps = min(config.validate_every, total_steps - learner.steps_done)
            start = time.perf_counter()
            diagnostics = learner.train_step(train_set, steps, rng)
            learn_seconds = time.perf_counter() - start

            start = time.perf_counter()
            val_metrics = validate(network, validation, batch_size, device)
            metrics = (
                {f"learn/{name}": value for name, value in diagnostics.items()}
                | {f"val/{name}": value for name, value in val_metrics.items()}
                | {
                    "learn/epoch": epoch(),
                    "time/positions_per_second": steps * batch_size / learn_seconds,
                    "time/validate_seconds": time.perf_counter() - start,
                }
            )
            log_metrics(writer, metrics, learner.steps_done)
            logger.info(describe(learner.steps_done, total_steps, metrics))

            if learner.steps_done % config.checkpoint_every == 0:
                save_checkpoint(run_dir, network, learner, config, epoch())
    finally:
        save_checkpoint(run_dir, network, learner, config, epoch())  # also after Ctrl+C or a crash
        writer.close()
    return run_dir
