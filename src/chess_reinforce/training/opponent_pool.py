import random
from dataclasses import dataclass
from pathlib import Path

import torch

from chess_reinforce.agents.base import Agent
from chess_reinforce.agents.factory import build_agent, load_policy_network
from chess_reinforce.agents.policy_agent import PolicyAgent, PolicyModel
from chess_reinforce.training.training_config import SelfPlayConfig

SELF_LABEL = "self"
PAST_SELF_LABEL = "past_self"


@dataclass(frozen=True)
class Opponent:
    label: str  # "self", "past_self", "material", ...
    agent: Agent

    @property
    def is_self(self):
        return self.label == "self"


class OpponentPool:
    def __init__(self, config: SelfPlayConfig, run_dir: Path, device: torch.device) -> None:
        self._config = config
        self._device = device
        self._dirs = (*config.pool_dirs, run_dir)  # oldest first: the current run's checkpoints are the most recent
        self._networks: dict[Path, PolicyModel] = {}
        for spec in config.pool_baselines:
            build_agent(spec, seed=0, device=device)  # fail at start-up on a typo, not at iteration 137

    def checkpoints(self) -> list[Path]:
        paths = [path for directory in self._dirs for path in sorted(directory.glob("checkpoint_*.pt"))]
        return paths[-self._config.pool_size :]

    def sample(self, learner: PolicyAgent, seed: int) -> Opponent:
        rng = random.Random(seed)
        choices: list[str | Path] = [*self._config.pool_baselines, *self.checkpoints()]
        if not choices or rng.random() < self._config.self_play_prob:
            return Opponent(SELF_LABEL, learner)

        choice = rng.choice(choices)
        if isinstance(choice, Path):
            return Opponent(PAST_SELF_LABEL, PolicyAgent(self._network(choice), greedy=False, seed=seed))
        return Opponent(choice, build_agent(choice, seed, self._device))

    def _network(self, path: Path) -> PolicyModel:
        if path not in self._networks:
            self._networks[path] = load_policy_network(path, self._device)
        return self._networks[path]
