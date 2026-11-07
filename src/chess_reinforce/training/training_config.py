from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from chess_reinforce.models.registry import MODEL_CLASSES


class TrainConfig(BaseModel):
    """All hyperparameters of a REINFORCE run. Saved as config.json with each run."""

    model_config = ConfigDict(frozen=True)

    iterations: int = Field(default=500, ge=1)
    games_per_iteration: int = Field(default=32, ge=1)
    max_plies: int = Field(default=400, ge=1)

    gamma: float = Field(default=1.0, gt=0, le=1)
    learning_rate: float = Field(default=1e-3, gt=0, le=1)
    entropy_coef: float = Field(default=0.01, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0)

    channels: int = Field(default=64, ge=1)
    num_layers: int = Field(default=4, ge=1)

    eval_every: int = Field(default=25, ge=1)
    eval_pairs: int = Field(default=20, ge=1)
    checkpoint_every: int = Field(default=50, ge=1)
    log_every: int = Field(default=25, ge=1)

    seed: int = 0
    output_dir: Path = Path("runs/reinforce")


class PPOConfig(TrainConfig):
    learning_rate: float = Field(default=3e-4, gt=0, le=1)
    entropy_coef: float = Field(default=0.001, ge=0)
    gae_lambda: float = Field(default=0.95, ge=0, le=1)
    clip_epsilon: float = Field(default=0.2, gt=0, lt=1)
    ppo_epochs: int = Field(default=4, ge=1)
    minibatch_size: int = Field(default=256, ge=2)
    value_coef: float = Field(default=0.5, ge=0)
    target_kl: float = Field(default=0.03, gt=0)
    output_dir: Path = Path("runs/ppo")
    model: str = "actor_critic"

    @field_validator("model")
    @classmethod
    def known_model(cls, value: str) -> str:
        if value not in MODEL_CLASSES:
            raise ValueError(f"{value} model not found, expected model from {sorted(MODEL_CLASSES)}")

        return value


class SelfPlayConfig(PPOConfig):
    init_checkpoint: Path | None = None
    self_play_prob: float = Field(default=0.8, ge=0, le=1)
    pool_baselines: tuple[str, ...] = ()
    pool_dirs: tuple[Path, ...] = ()
    pool_size: int = Field(default=5, ge=1)
    reference_checkpoint: Path | None = None
    eval_opening_plies: int = Field(default=4, ge=0)
    output_dir: Path = Path("runs/self_play")
