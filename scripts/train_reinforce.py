"""Train a REINFORCE policy against RandomAgent.

Every TrainConfig field is a command-line option, for example:
    uv run python scripts/train_reinforce.py --iterations 1000 --learning-rate 3e-4
"""

import argparse

from loguru import logger

from chess_reinforce.training.reinforce_trainer import train
from chess_reinforce.training.training_config import PPOConfig, TrainConfig


def parse_config[ConfigT: TrainConfig](config_class: type[ConfigT], description: str) -> ConfigT:
    """Build a config from the command line: every field becomes an option such as --learning-rate."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, field in config_class.model_fields.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=field.annotation, default=None, help=f"default: {field.default}")
    overrides = {name: value for name, value in vars(parser.parse_args()).items() if value is not None}
    return config_class(**overrides)


def main() -> None:
    config = parse_config(PPOConfig)
    logger.info("Training with {}", config)
    run_dir = train(config)
    logger.info("Done. Results in {}", run_dir)


if __name__ == "__main__":
    main()
