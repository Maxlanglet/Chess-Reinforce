"""Train with PPO in self-play: the current network, past checkpoints and optional baselines as opponents.

Every SelfPlayConfig field is a command-line option, for example:
    make train-self-play ARGS="--init-checkpoint runs/ppo/20261103-205551/checkpoint_0500.pt \
        --reference-checkpoint runs/ppo/20261103-205551/checkpoint_0500.pt \
        --pool-dirs runs/ppo/20261103-205551 --iterations 300"
"""

from loguru import logger

from chess_reinforce.training.cli import parse_config
from chess_reinforce.training.ppo_trainer import train
from chess_reinforce.training.training_config import SelfPlayConfig


def main() -> None:
    config = parse_config(SelfPlayConfig, __doc__)
    logger.info("Training with {}", config)
    run_dir = train(config)
    logger.info("Done. Results in {}", run_dir)


if __name__ == "__main__":
    main()
