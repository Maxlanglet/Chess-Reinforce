r"""Phase S5: train an AlphaZero network on positions from human games (data/shards/<dataset>), with validation and checkpoints.

Usage:
    make train-supervised
    make train-supervised ARGS="--set learner.value_coef=0.25 --set epochs=3"

    # a few minutes on the real dataset, to check the step-0 numbers and the speed:
    uv run python scripts/train_supervised.py configs/supervised_small.toml --set output_dir=runs/supervised_smoke \
        --set epochs=0.02 --set validate_every=100 --set checkpoint_every=500 --set learner.warmup_steps=50
"""

from loguru import logger

from chess_reinforce.supervised.config import load_config
from chess_reinforce.supervised.trainer import train
from chess_reinforce.training.cli import parse_toml_args


def main() -> None:
    config, source = parse_toml_args(load_config, __doc__)
    run_dir = train(config, source)
    logger.info("done: {}", run_dir)


if __name__ == "__main__":
    main()
