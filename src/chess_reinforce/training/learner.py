import math

import numpy as np
import torch
from torch import nn

from chess_reinforce.algorithms.alphazero_loss import alphazero_loss
from chess_reinforce.training.alphazero_config import LearnerConfig
from chess_reinforce.training.replay_buffer import Batch, BatchSource


class LearnerError(Exception):
    pass


def build_optimizer(network: nn.Module, config: LearnerConfig) -> torch.optim.AdamW:
    decay = [p for p in network.parameters() if p.ndim > 1]  # if different than batch norm and biaises steps
    no_decay = [p for p in network.parameters() if p.ndim <= 1]
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.learning_rate)


def lr_factor(step: int, warmup_steps: int, total_steps: int, min_ratio: float) -> float:
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if step >= total_steps:
        return min_ratio
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def batch_to_tensor(batch: Batch, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return [
        torch.from_numpy(batch.planes).to(device),
        torch.from_numpy(batch.mask).to(device),
        torch.from_numpy(batch.pi).to(device),
        torch.from_numpy(batch.z).to(device),
    ]


class Learner:
    def __init__(self, network: nn.Module, config: LearnerConfig, total_steps: int, device: torch.device) -> None:
        if config.warmup_steps >= total_steps:
            raise LearnerError(f"warmup_steps ({config.warmup_steps}) must be smaller than total_steps ({total_steps})")
        self._network = network
        self._config = config
        self._device = device
        self.optimizer = build_optimizer(network, config)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lambda step: lr_factor(step, config.warmup_steps, total_steps, config.min_lr_ratio),
        )
        self.steps_done = 0

    def train_step(self, buffer: BatchSource, num_steps: int, rng: np.random.Generator) -> dict[str, float]:
        if num_steps < 1:
            raise LearnerError(f"num_steps must be at least 1, got {num_steps}")

        self._network.train()
        history: list[dict[str, float]] = []
        threshold = self._config.kl_threshold

        try:
            for _ in range(num_steps):
                history.append(self._step(buffer.sample_batch(self._config.batch_size, rng)))
                if threshold is not None and len(history) >= 4 and sum(step["policy_kl"] for step in history) / len(history) > threshold:
                    break  # the iteration moved the policy far enough; the remaining steps would only drift further
        finally:
            self._network.eval()

        return {key: sum(step[key] for step in history) / len(history) for key in history[0]}

    def _step(self, batch: Batch) -> dict[str, float]:
        planes, masks, pi, z = batch_to_tensor(batch, self._device)
        logits, values = self._network(planes)
        loss, diagnostics = alphazero_loss(logits, values, masks, pi, z, self._config.value_coef)
        if not math.isfinite(loss.item()):
            raise LearnerError(f"Non finite loss at step: {self.steps_done}; {diagnostics}")

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self._network.parameters(), self._config.max_grad_norm).item()
        learning_rate = self.scheduler.get_last_lr()[0]
        self.optimizer.step()
        self.scheduler.step()
        self.steps_done += 1

        return diagnostics | {
            "grad_norm": grad_norm,
            "grad_clipped": float(grad_norm > self._config.max_grad_norm),
            "learning_rate": learning_rate,
        }
