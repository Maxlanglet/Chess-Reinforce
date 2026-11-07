"""Train a REINFORCE policy against RandomAgent.

Every TrainConfig field is a command-line option, for example:
    uv run python scripts/train_reinforce.py --iterations 1000 --learning-rate 3e-4

make train-self-play ARGS="--init-checkpoint runs/ppo/20261103-205551/checkpoint_0500.pt \
  --reference-checkpoint runs/ppo/20261103-205551/checkpoint_0500.pt \
  --pool-dirs runs/ppo/20261103-205551 --learning-rate 3e-4 --games-per-iteration 64 --iterations 300"
"""

from loguru import logger

from chess_reinforce.training.cli import parse_config
from chess_reinforce.training.reinforce_trainer import train
from chess_reinforce.training.training_config import TrainConfig


def main() -> None:
    config = parse_config(TrainConfig, __doc__)
    logger.info("Training with {}", config)
    run_dir = train(config)
    logger.info("Done. Results in {}", run_dir)


if __name__ == "__main__":
    main()
