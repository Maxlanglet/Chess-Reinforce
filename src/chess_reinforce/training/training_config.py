from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class TrainConfig(BaseModel):
    """All hyperparameters of a REINFORCE run. Saved as config.json with each run."""

    model_config = ConfigDict(frozen=True)

    iterations: int = Field(default=500, ge=1)
    games_per_iteration: int = Field(default=32, ge=2)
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
