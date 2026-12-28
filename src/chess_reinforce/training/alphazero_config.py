from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field, model_validator

from chess_reinforce.algorithms.mcts_config import MCTSConfig
from chess_reinforce.config_loading import (  # noqa: F401  re-exported for existing callers
    STRICT,
    ConfigOverrideError,
    apply_overrides,
    load_toml_config,
    parse_value,
    save_run_config,
)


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
    kl_threshold: float | None = Field(default=None, gt=0)  # stop the iteration once the mean policy KL per step crosses this; None disables the cap


class SupervisedMixConfig(BaseModel):
    """Replay supervised positions alongside self-play samples: the fine-tuning anchor against forgetting (docs/supervised/09_finetuning.md)."""

    model_config = STRICT

    directory: Path = Path("data/shards/2018-06")
    split: str = "train"
    fraction: float = Field(default=0.25, gt=0, lt=1)  # share of each batch drawn from the dataset instead of the replay buffer
    smoothing: float = Field(default=0.0, ge=0, lt=1)  # label smoothing for the dataset's policy targets, as in the supervised run


class EvaluationConfig(BaseModel):
    model_config = STRICT

    every: int = Field(default=1, ge=1)  # iterations between evaluation matches
    pairs: int = Field(default=20, ge=1)  # candidate vs best; one pair = one game with each colour
    gate_threshold: float = Field(default=0.55, gt=0.5, le=1)  # the candidate replaces best at or above this score
    consecutive_passes: int = Field(default=1, ge=1)  # promotions need this many passing evaluations in a row; a single lucky match no longer replaces best
    anchor_threshold: float = Field(default=0.5, gt=0, le=1)  # the candidate must also hold at least this score against the iteration-0 network to be promoted; 1.0 disables the anchor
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
    supervised_mix: SupervisedMixConfig | None = None  # None: self-play only; set to mix supervised positions into every batch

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


def load_config(path: Path, overrides: Sequence[str] = ()) -> AlphaZeroConfig:
    return load_toml_config(AlphaZeroConfig, path, overrides)
