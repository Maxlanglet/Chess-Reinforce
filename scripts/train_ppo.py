"""Train an actor-critic network with PPO against RandomAgent.

Every PPOConfig field is a command-line option, for example:
    uv run python scripts/train_ppo.py --iterations 300 --learning-rate 1e-3

make train-ppo ARGS="--iterations 500 --games-per-iteration 64 --learning-rate 1e-3"
"""

from loguru import logger

from chess_reinforce.training.cli import parse_config
from chess_reinforce.training.ppo_trainer import train
from chess_reinforce.training.training_config import PPOConfig


def main() -> None:
    config = parse_config(PPOConfig, __doc__)
    logger.info("Training with {}", config)
    run_dir = train(config)
    logger.info("Done. Results in {}", run_dir)


if __name__ == "__main__":
    main()
