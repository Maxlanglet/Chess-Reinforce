import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import get_origin

from pydantic import BaseModel

from chess_reinforce.training.alphazero_config import AlphaZeroConfig, load_config
from chess_reinforce.training.training_config import TrainConfig


def parse_config[ConfigT: TrainConfig](config_class: type[ConfigT], description: str | None) -> ConfigT:
    """Build a config from the command line: every field becomes an option such as --learning-rate.
    Values stay strings here; pydantic converts and validates them ("64" -> int, "runs/x" -> Path).
    Tuple fields take several values: --pool-baselines random material.
    """
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, field in config_class.model_fields.items():
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            nargs="+" if get_origin(field.annotation) is tuple else None,
            default=None,
            help=f"default: {field.default}",
        )
    overrides = {name: value for name, value in vars(parser.parse_args()).items() if value is not None}
    return config_class(**overrides)


def parse_toml_args[ConfigT: BaseModel](load: Callable[[Path, Sequence[str]], ConfigT], description: str | None) -> tuple[ConfigT, Path]:
    """A TOML config file, plus optional --set section.key=value overrides."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="TOML experiment config, e.g. configs/alphazero_small.toml")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="e.g. --set learner.learning_rate=3e-4")
    args = parser.parse_args()
    return load(args.config, args.overrides), args.config


def parse_alphazero_args(description: str | None) -> tuple[AlphaZeroConfig, Path]:
    return parse_toml_args(load_config, description)
