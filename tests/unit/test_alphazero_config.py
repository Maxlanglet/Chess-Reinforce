from pathlib import Path

import pytest
from pydantic import ValidationError

from chess_reinforce.training.alphazero_config import (
    AlphaZeroConfig,
    ConfigOverrideError,
    apply_overrides,
    load_config,
    parse_value,
    save_run_config,
)

CONFIG_DIR = Path(__file__).parents[2] / "configs"


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


# The shipped config files


@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("alphazero_*.toml")), ids=lambda p: p.name)
def test_shipped_configs_load(path: Path) -> None:
    load_config(path)


def test_empty_file_gives_the_defaults(tmp_path: Path) -> None:
    assert load_config(write(tmp_path, "")) == AlphaZeroConfig()


def test_sections_are_read(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, "iterations = 3\n[mcts]\nnum_simulations = 50\n[learner]\nwarmup_steps = 10\n"))

    assert config.iterations == 3
    assert config.mcts.num_simulations == 50
    assert config.total_steps == 3 * config.steps_per_iteration


# Typos must fail loudly


def test_unknown_top_level_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, "iteration = 3\n"))


def test_unknown_section_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, "[mcts]\nnum_simulation = 50\n"))


def test_top_level_key_under_a_section_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, "[evaluation]\npairs = 4\nseed = 1\n"))  # seed lands in [evaluation]


# Cross-section checks


def test_warmup_must_fit_in_the_run(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, "iterations = 1\nsteps_per_iteration = 10\n[learner]\nwarmup_steps = 10\n"))


def test_min_size_must_cover_a_batch(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, "[buffer]\nmin_size = 100\n[learner]\nbatch_size = 256\n"))


def test_capacity_must_cover_min_size(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, "[buffer]\ncapacity = 1000\nmin_size = 2000\n"))


def test_config_is_read_only() -> None:
    config = AlphaZeroConfig()
    with pytest.raises(ValidationError):
        config.iterations = 5


# --set overrides


@pytest.mark.parametrize(("text", "expected"), [("3e-4", 3e-4), ("100_000", 100_000), ("true", True), ('"x"', "x"), ("runs/test", "runs/test")])
def test_values_are_parsed_with_toml_rules(text: str, expected: object) -> None:
    assert parse_value(text) == expected


def test_overrides_win_over_the_file(tmp_path: Path) -> None:
    path = write(tmp_path, "[learner]\nlearning_rate = 1e-3\n")

    config = load_config(path, ["learner.learning_rate=3e-4", "mcts.num_simulations=42", "seed=7"])

    assert config.learner.learning_rate == pytest.approx(3e-4)
    assert config.mcts.num_simulations == 42  # [mcts] is absent from the file: the section is created
    assert config.seed == 7


def test_overrides_do_not_modify_the_input() -> None:
    data = {"learner": {"learning_rate": 1e-3}}
    apply_overrides(data, ["learner.learning_rate=5e-4"])

    assert data == {"learner": {"learning_rate": 1e-3}}


def test_override_with_a_typo_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_config(write(tmp_path, ""), ["learner.learnig_rate=3e-4"])


@pytest.mark.parametrize("override", ["learner.learning_rate", "=3", "seed.x=1"])
def test_malformed_overrides_are_rejected(override: str) -> None:
    with pytest.raises(ConfigOverrideError):
        apply_overrides({"seed": 0}, [override])


# Saved with the run


def test_run_config_is_saved_and_round_trips(tmp_path: Path) -> None:
    source = write(tmp_path, "# my comment\niterations = 3\n[learner]\nwarmup_steps = 10\n")
    config = load_config(source, ["seed=9"])
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    save_run_config(config, source, run_dir)

    assert (run_dir / "config.toml").read_text() == source.read_text()
    assert AlphaZeroConfig.model_validate_json((run_dir / "config.resolved.json").read_text()) == config
