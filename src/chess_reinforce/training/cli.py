import argparse
from typing import get_origin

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
