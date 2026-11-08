"""Train an AlphaZero network: self-play with MCTS, replay buffer, gradient steps, checkpoints.

Usage:
    make train-alphazero CONFIG=configs/alphazero_smoke.toml
    make train-alphazero CONFIG=configs/alphazero_small.toml ARGS="--set learner.learning_rate=3e-4"
"""

from loguru import logger

from chess_reinforce.training.cli import parse_alphazero_args
from chess_reinforce.training.trainer import train


def main() -> None:
    config, source = parse_alphazero_args(__doc__)
    run_dir = train(config, source)
    logger.info("done: {}", run_dir)


if __name__ == "__main__":
    main()
