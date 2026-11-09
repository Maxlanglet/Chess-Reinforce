import copy
import shutil
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from chess_reinforce.algorithms.mcts_config import MCTSConfig

STRICT = ConfigDict(frozen=True, extra="forbid")  # unknown keys are errors: a typo must not silently keep a default


class NetworkConfig(BaseModel):
    model_config = STRICT

    channels: int = Field(default=64, ge=1)
    num_layers: int = Field(default=6, ge=1)
    value_channels: int = Field(default=4, ge=1)
    value_hidden: int = Field(default=64, ge=1)


class SelfPlayGamesConfig(BaseModel):
    model_config = STRICT

    games_per_iteration: int = Field(default=32, ge=1)
    max_plies: int = Field(default=300, ge=1)
    sampling_plies: int = Field(default=30, ge=0)  # temperature 1 for this many plies, then the most visited move
    workers: int = Field(default=1, ge=1)
    q_weight: float = Field(default=0.0, ge=0, le=1)  # value target = (1 - w) * game result + w * root search value
    truncation_scale: float | None = Field(default=None, gt=0)  # cut games: z = tanh(material / scale); None keeps 0

    @model_validator(mode="after")
    def check_num_workers(self) -> "SelfPlayGamesConfig":
        if self.games_per_iteration < self.workers:
            raise ValueError(f"games_per_iteration requires more games than workers, got {self.games_per_iteration} for {self.workers} workers")
        return self


class BufferConfig(BaseModel):
    model_config = STRICT

    capacity: int = Field(default=100_000, ge=1)
    min_size: int = Field(default=4_096, ge=1)  # no training until the buffer holds this many samples


class LearnerConfig(BaseModel):
    model_config = STRICT

    batch_size: int = Field(default=256, ge=2)  # batch norm in train() mode needs at least 2 positions
    learning_rate: float = Field(default=1e-3, gt=0, le=1)
    weight_decay: float = Field(default=1e-4, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    value_coef: float = Field(default=1.0, ge=0)
    warmup_steps: int = Field(default=200, ge=0)
    min_lr_ratio: float = Field(default=0.05, ge=0, le=1)


class EvaluationConfig(BaseModel):
    model_config = STRICT

    every: int = Field(default=1, ge=1)  # iterations between evaluation matches
    pairs: int = Field(default=20, ge=1)  # candidate vs best; one pair = one game with each colour
    gate_threshold: float = Field(default=0.55, gt=0.5, le=1)  # the candidate replaces best at or above this score
    num_simulations: int = Field(default=100, ge=2)
    opening_plies: int = Field(default=4, ge=0)  # random opening moves, otherwise noiseless games repeat
    baseline_pairs: int = Field(default=5, ge=0)  # games against random and material; 0 disables them
    gating: bool = False  # False: self-play always uses the latest network; matches are only measured (AlphaZero 2018)


class AlphaZeroConfig(BaseModel):
    """Everything about an AlphaZero run. Loaded from TOML, saved next to the run's results."""

    model_config = STRICT

    iterations: int = Field(default=200, ge=1)
    steps_per_iteration: int = Field(default=80, ge=1)
    checkpoint_every: int = Field(default=1, ge=1)
    seed: int = 0
    output_dir: Path = Path("runs/alphazero")
    init_checkpoint: Path | None = None

    network: NetworkConfig = Field(default_factory=NetworkConfig)
    mcts: MCTSConfig = Field(default_factory=MCTSConfig)
    self_play: SelfPlayGamesConfig = Field(default_factory=SelfPlayGamesConfig)
    buffer: BufferConfig = Field(default_factory=BufferConfig)
    learner: LearnerConfig = Field(default_factory=LearnerConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @property
    def total_steps(self) -> int:
        return self.iterations * self.steps_per_iteration

    @model_validator(mode="after")
    def check_sections_agree(self) -> "AlphaZeroConfig":
        if self.learner.warmup_steps >= self.total_steps:
            raise ValueError(f"learner.warmup_steps ({self.learner.warmup_steps}) must be smaller than iterations * steps_per_iteration ({self.total_steps})")
        if self.buffer.min_size < self.learner.batch_size:
            raise ValueError(f"buffer.min_size ({self.buffer.min_size}) must be at least learner.batch_size ({self.learner.batch_size})")
        if self.buffer.capacity < self.buffer.min_size:
            raise ValueError(f"buffer.capacity ({self.buffer.capacity}) must be at least buffer.min_size ({self.buffer.min_size})")
        return self


class ConfigOverrideError(ValueError):
    pass


def parse_value(text: str) -> Any:
    """Read an override value with TOML's rules (3e-4 -> float, true -> bool); anything else stays a string."""
    try:
        return tomllib.loads(f"value = {text}")["value"]
    except tomllib.TOMLDecodeError:
        return text


def apply_overrides(data: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply 'section.key=value' overrides to the raw TOML data. Unknown keys are left for pydantic to reject."""
    result = copy.deepcopy(data)
    for override in overrides:
        path, sep, text = override.partition("=")
        if not sep or not path:
            raise ConfigOverrideError(f"Expected KEY=VALUE, got {override!r}")
        *sections, key = path.strip().split(".")
        node = result
        for section in sections:
            node = node.setdefault(section, {})
            if not isinstance(node, dict):
                raise ConfigOverrideError(f"{section!r} in {path!r} is a value, not a section")
        node[key] = parse_value(text.strip())
    return result


def load_config(path: Path, overrides: Sequence[str] = ()) -> AlphaZeroConfig:
    with path.open("rb") as file:
        data = tomllib.load(file)
    return AlphaZeroConfig.model_validate(apply_overrides(data, overrides))


def save_run_config(config: AlphaZeroConfig, source: Path, run_dir: Path) -> None:
    shutil.copyfile(source, run_dir / "config.toml")  # as written, with its comments
    (run_dir / "config.resolved.json").write_text(config.model_dump_json(indent=2))  # defaults and --set overrides applied
