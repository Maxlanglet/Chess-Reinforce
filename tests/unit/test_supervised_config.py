from pathlib import Path

import pytest
from pydantic import ValidationError

from chess_reinforce.supervised.config import SupervisedConfig, load_config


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
