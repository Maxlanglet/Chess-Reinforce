from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from chess_reinforce.agents.base import Agent
from chess_reinforce.agents.material_agent import MaterialAgent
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


def load_initial_weights(session: TrainingSession, checkpoint: Path) -> None:
    """Warm start: copy a checkpoint's weights into the session's network. The optimizer starts fresh."""
    state = torch.load(checkpoint, map_location=session.device, weights_only=True)
    if state.get("model") != session.model_name:
        raise ValueError(f"{checkpoint} holds a {state.get('model')!r} network, expected {session.model_name!r}")
    session.network.load_state_dict(state["network"])


def make_run_dir(output_dir: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = output_dir / stamp
    suffix = 1
    while run_dir.exists():  # two runs started within the same second
        run_dir = output_dir / f"{stamp}-{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True)
    return run_dir


def create_session(config: TrainConfig, model_name: str) -> TrainingSession:
    run_dir = make_run_dir(config.output_dir)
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


def evaluate(iteration: int, session: TrainingSession, config: TrainConfig, step: int, reference: PolicyModel | None = None, opening_plies: int = 0) -> dict[str, float]:

    seed = EVAL_SEED_OFFSET + iteration
    session.network.eval()
    agent = PolicyAgent(session.network, greedy=True, seed=seed)
    opponents: dict[str, Agent] = {
        "random": RandomAgent(seed),
        "material": MaterialAgent(seed=seed),
    }

    if reference is not None:
        opponents["reference"] = PolicyAgent(reference, greedy=True, seed=seed)

    metrics: dict[str, float] = {}

    for label, opponent in opponents.items():
        result, _ = play_match(agent, opponent, config.eval_pairs, config.max_plies, opening_plies=opening_plies, seed=seed)
        metrics |= {
            f"eval/{label}/score": result.score,
            f"eval/{label}/wins": float(result.wins),
            f"eval/{label}/draws": float(result.draws),
            f"eval/{label}/losses": float(result.losses),
            f"eval/{label}/unfinished": float(result.unfinished),
        }
        metrics |= {f"eval/{label}/end/{reason}": float(count) for reason, count in result.terminations.items()}

    # log the weights for layers weights histogram
    for name, parameter in session.network.named_parameters():
        session.writer.add_histogram(f"weights/{name}", parameter, step)

    return metrics


def describe_eval(metrics: dict[str, float]) -> str:
    """One log line, e.g. 'random 100.0% | material 12.5% | reference 50.0%'."""
    scores = {key.split("/")[1]: value for key, value in metrics.items() if key.startswith("eval/") and key.endswith("/score")}
    return " | ".join(f"{label} {score:.1%}" for label, score in scores.items())
