import math
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from chess_reinforce.config_loading import STRICT, load_toml_config
from chess_reinforce.training.alphazero_config import LearnerConfig, NetworkConfig

Speed = Literal["ultrabullet", "bullet", "blitz", "rapid", "classical", "correspondence"]
DedupWeight = Literal["one", "sqrt", "count"]  # weight of a position merged from n games: 1, sqrt(n) or n


class DataConfig(BaseModel):
    model_config = STRICT

    raw_dir: Path = Path("data/raw")
    dataset_dir: Path = Path("data/shards")
    min_rating: int = Field(default=2000, ge=0)  # both players
    speeds: tuple[Speed, ...] = Field(default=("blitz", "rapid", "classical"), min_length=1)
    terminations: tuple[str, ...] = Field(default=("Normal",), min_length=1)  # "Time forfeit", "Abandoned": the result says nothing about the position
    min_plies: int = Field(default=20, ge=1)
    require_evals: bool = False  # keep only games with Lichess's [%eval] comments (about 9% of them)
    min_eval_depth: int = Field(default=20, ge=0)  # evaluations database: shallower browser analyses are dropped
    skip_plies: int = Field(default=0, ge=0)
    val_fraction: float = Field(default=0.02, gt=0, lt=1)  # split by game
    test_fraction: float = Field(default=0.02, gt=0, lt=1)
    dedup_plies: int = Field(default=20, ge=0)  # positions before this ply are merged across games; 97.7% of duplicates are there
    dedup_weight: DedupWeight = "sqrt"
    workers: int = Field(default=8, ge=1)
    shard_size: int = Field(default=1_000_000, ge=1)

    @model_validator(mode="after")
    def check_splits(self) -> "DataConfig":
        if self.val_fraction + self.test_fraction >= 1:
            raise ValueError(f"val_fraction + test_fraction must leave games for training, got {self.val_fraction} + {self.test_fraction}")
        return self


class SupervisedConfig(BaseModel):
    """Everything about a supervised run. Loaded from TOML, saved next to the run's results."""

    model_config = STRICT

    seed: int = 0
    output_dir: Path = Path("runs/supervised")
    dataset: str = "2018-06"
    epochs: float = Field(default=1.0, gt=0)
    smoothing: float = Field(default=0.0, ge=0, lt=1)
    validate_every: int = Field(default=1_000, ge=1)
    val_positions: int = Field(default=50_000, ge=1)
    checkpoint_every: int = Field(default=5_000, ge=1)

    data: DataConfig = Field(default_factory=DataConfig)
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    learner: LearnerConfig = Field(default_factory=LearnerConfig)

    @property
    def dataset_path(self) -> Path:
        return self.data.dataset_dir / self.dataset

    def total_steps(self, train_records: int) -> int:
        return math.ceil(self.epochs * train_records / self.learner.batch_size)

    @model_validator(mode="after")
    def check_checkpoints_follow_validations(self) -> "SupervisedConfig":
        if self.checkpoint_every % self.validate_every != 0:
            raise ValueError(f"checkpoint_every ({self.checkpoint_every}) must be a multiple of validate_every ({self.validate_every}): checkpoints are saved after a validation")
        return self


def load_config(path: Path, overrides: Sequence[str] = ()) -> SupervisedConfig:
    return load_toml_config(SupervisedConfig, path, overrides)
