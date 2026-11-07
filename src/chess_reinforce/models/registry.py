"""Names under which networks are saved in checkpoints, and the classes they rebuild."""

from chess_reinforce.agents.policy_agent import PolicyModel
from chess_reinforce.models.actor_critic import ActorCriticNetwork
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.models.policy_network import PolicyNetwork

MODEL_CLASSES: dict[str, type[PolicyModel]] = {"policy": PolicyNetwork, "actor_critic": ActorCriticNetwork, "alpha_zero": AlphaZeroNetwork}
