from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from chess_reinforce.agents.policy_agent import PolicyAgent, PolicyModel
from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.evaluation.match import play_match
from chess_reinforce.models.registry import MODEL_CLASSES
from chess_reinforce.training.training_config import TrainConfig

EVAL_SEED_OFFSET = 1_000_000  # keeps evaluation seeds separate from training seeds


@dataclass
class TrainingSession:
    run_dir: Path
    device: torch.device
    model_name: str
    network: PolicyModel
    optimizer: torch.optim.Optimizer
    writer: SummaryWriter


def create_session(config: TrainConfig, model_name: str) -> TrainingSession:
    run_dir = config.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(config.model_dump_json(indent=2))

    torch.manual_seed(config.seed)  # before building the network: the initial weights are random
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network_class = MODEL_CLASSES[model_name]
    network = network_class(channels=config.channels, num_layers=config.num_layers).to(device)

    optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
    writer = SummaryWriter(log_dir=run_dir)
    writer.add_text("config", f"```json\n{config.model_dump_json(indent=2)}\n```")

    return TrainingSession(run_dir, device, model_name, network, optimizer, writer)


def save_checkpoint(session: TrainingSession, iterations_done: int) -> Path:
    path = session.run_dir / f"checkpoint_{(iterations_done):04d}.pt"
    torch.save(
        {
            "iteration": iterations_done,
            "model": session.model_name,
            "network": session.network.state_dict(),
            "optimizer": session.optimizer.state_dict(),
        },
        path,
    )
    return path


def log_metrics(writer: SummaryWriter, metrics: dict[str, float], step: int) -> None:
    for name, value in metrics.items():
        writer.add_scalar(name, value, step)


def evaluate(iteration: int, session: TrainingSession, config: TrainConfig, step: int) -> dict[str, float]:

    seed = EVAL_SEED_OFFSET + iteration
    agent = PolicyAgent(session.network, greedy=True, seed=seed)
    result, _ = play_match(agent, RandomAgent(seed), config.eval_pairs, config.max_plies)

    # log the weights for layers weights histogram
    for name, parameter in session.network.named_parameters():
        session.writer.add_histogram(f"weights/{name}", parameter, step)

    return {
        "eval/score": result.score,
        "eval/wins": float(result.wins),
        "eval/draws": float(result.draws),
        "eval/losses": float(result.losses),
        "eval/unfinished": float(result.unfinished),
    }
