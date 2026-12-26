from pathlib import Path

import pytest
from pydantic import ValidationError
import torch

from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.supervised.config import SupervisedConfig, load_config
from chess_reinforce.training.alphazero_config import LearnerConfig
from chess_reinforce.training.learner import Learner

CPU = torch.device("cpu")


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


def test_shipped_config_loads():
    load_config(Path("configs/supervised_small.toml"))


def test_empty_file_gives_defaults(tmp_path):
    assert load_config(write(tmp_path, "")) == SupervisedConfig()


def test_unknown_key_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, "[data]\nmin_ratin = 2200\n"))


def test_override(tmp_path):
    config = load_config(write(tmp_path, ""), ["data.min_rating=2200", "learner.batch_size=512"])
    assert config.data.min_rating == 2200
    assert config.learner.batch_size == 512


def test_splits_must_leave_training_games(tmp_path):
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, "[data]\nval_fraction = 0.5\ntest_fraction = 0.5\n"))

def test_supervised_config_strict_keys():
    with pytest.raises(ValidationError):
        SupervisedConfig.model_validate({"epoch": 2}) #typo

def test_total_steps_rounds_up():
    total_records = 100
    learner_config = LearnerConfig(warmup_steps=1)
    config = SupervisedConfig(epochs=0.001, learner=learner_config)

    assert config.total_steps(total_records) == 1