"""Play a match between two agents and save the results.

Agents: random, material[:depth], policy:<checkpoint.pt> (greedy) or policy-sample:<checkpoint.pt>,
mcts:<checkpoint.pt>[@simulations] (network + search) or mcts-uniform[:simulations] (search only).
REINFORCE and PPO checkpoints are both loaded with "policy:"; "mcts:" needs a checkpoint with a value head.

Usage:
    uv run python scripts/play_baseline.py --agent material --opponent random --pairs 50
    uv run python scripts/play_baseline.py \
        --agent policy:runs/ppo/20261103-205551/checkpoint_0350.pt \
        --opponent policy:runs/reinforce/20261102-191700/checkpoint_0499.pt --pairs 50 --save-pgn

    make play ARGS="--agent policy:runs/ppo/20261103-205551/checkpoint_0350.pt --opponent random --pairs 100"
    make play ARGS="--agent policy:runs/ppo/20261103-205551/checkpoint_0500.pt --opponent random --pairs 100"
    make play ARGS="--agent policy:runs/ppo/20261103-205551/checkpoint_0500.pt --opponent policy:runs/reinforce/20261102-191700/checkpoint_0499.pt --pairs 100 --save-pgn"
    make play ARGS="--agent material --opponent policy:runs/ppo/20261103-205551/checkpoint_0500.pt --pairs 50"
"""

from pathlib import Path

import torch

from chess_reinforce.agents.base import Agent
from chess_reinforce.agents.material_agent import MaterialAgent
from chess_reinforce.agents.mcts_agent import MCTSAgent
from chess_reinforce.agents.policy_agent import PolicyAgent, PolicyModel
from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.algorithms.evaluator import NetworkEvaluator, UniformEvaluator
from chess_reinforce.algorithms.mcts_config import MCTSConfig
from chess_reinforce.models.policy_network import PolicyNetwork
from chess_reinforce.models.registry import MODEL_CLASSES
from chess_reinforce.training.training_config import TrainConfig

AGENT_SPEC_HELP = "random | material[:depth] | policy:<checkpoint.pt> | policy-sample:<checkpoint.pt> | mcts:<checkpoint.pt>[@simulations] | mcts-uniform[:simulations]"


def load_policy_network(checkpoint: Path, device: torch.device) -> PolicyModel:
    """Rebuild the network from the run's config.json and load the checkpoint weights.
    Checkpoints saved before the "model" key existed are REINFORCE policy networks.
    """
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if "network_config" in state:
        network = MODEL_CLASSES[state["model"]](**state["network_config"])
    else:
        config = TrainConfig.model_validate_json((checkpoint.parent / "config.json").read_text())
        network = MODEL_CLASSES[state.get("model", "policy")](channels=config.channels, num_layers=config.num_layers)
    network.load_state_dict(state["network"])
    return network.to(device).eval()


def _mcts_config(simulations: str) -> MCTSConfig:
    return MCTSConfig(num_simulations=int(simulations)) if simulations else MCTSConfig()


def build_agent(spec: str, seed: int, device: torch.device) -> Agent:
    kind, _, argument = spec.partition(":")
    match kind:
        case "random":
            return RandomAgent(seed)
        case "material":
            depth = int(argument) if argument else 2
            return MaterialAgent(max_depth=depth, seed=seed)
        case "policy" | "policy-sample":
            if not argument:
                raise ValueError(f"{kind} needs a checkpoint path: {kind}:<file.pt>")
            network = load_policy_network(Path(argument), device)
            return PolicyAgent(network, greedy=kind == "policy", seed=seed)
        case "mcts":
            checkpoint, _, simulations = argument.partition("@")
            if not checkpoint:
                raise ValueError(f"mcts needs a checkpoint path: mcts:<file.pt>[@simulations], got {spec!r}")
            network = load_policy_network(Path(checkpoint), device)
            if isinstance(network, PolicyNetwork):
                raise ValueError(f"{checkpoint} is a policy-only network; MCTS needs a value head")
            return MCTSAgent(NetworkEvaluator(network), _mcts_config(simulations), seed)
        case "mcts-uniform":
            return MCTSAgent(UniformEvaluator(), _mcts_config(argument), seed)
        case _:
            raise ValueError(f"Unknown agent spec {spec!r}. Expected {AGENT_SPEC_HELP}")
