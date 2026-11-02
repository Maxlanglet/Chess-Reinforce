"""Train a REINFORCE policy against RandomAgent.

Every TrainConfig field is a command-line option, for example:
    uv run python scripts/train_reinforce.py --iterations 1000 --learning-rate 3e-4
"""

import argparse

from loguru import logger

from chess_reinforce.training.reinforce_trainer import train
from chess_reinforce.training.training_config import TrainConfig


def parse_config() -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, field in TrainConfig.model_fields.items():
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            type=field.annotation,
            default=None,
            help=f"default: {field.default}",
        )
    overrides = {name: value for name, value in vars(parser.parse_args()).items() if value is not None}
    return TrainConfig(**overrides)


def main() -> None:
    config = parse_config()
    logger.info("Training with {}", config)
    run_dir = train(config)
    logger.info("Done. Results in {}", run_dir)


if __name__ == "__main__":
    main()
