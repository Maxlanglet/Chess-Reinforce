import chess
import numpy as np
import torch

from chess_reinforce.environment.encoding import encode_board, legal_mask, move_to_index
from chess_reinforce.game import GameRecord
from chess_reinforce.models.policy_network import PolicyNetwork, mask_logits

GAMMA = 0.99


def outcome_for_agent(record: GameRecord, agent_color: chess.Color) -> float:
    outcome = record.outcome
    if outcome is None or outcome.winner is None:
        return 0.0

    return 1.0 if outcome.winner == agent_color else -1.0


def compute_returns(
    num_moves: int, outcome: float, gamma: float = GAMMA
) -> list[float]:
    return [outcome * gamma ** (num_moves - 1 - t) for t in range(num_moves)]


def agent_positions(
    record: GameRecord,
    agent_color: chess.Color,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    board = chess.Board()

    states, masks, actions = [], [], []

    for move in record.moves:
        if board.turn == agent_color:
            states.append(encode_board(board))
            masks.append(legal_mask(board))
            actions.append(move_to_index(move, board.turn))

        board.push(move)
    return np.stack(states), np.stack(masks), np.stack(actions, dtype=np.int64)


def normalize_advantages(returns: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if returns.numel() < 2:
        return returns - returns.mean()

    return (returns - returns.mean()) / (returns.std() + eps)


def reinforce_loss(
    network: PolicyNetwork,
    states: torch.Tensor,
    masks: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    entropy_coef: float,
) -> tuple[torch.Tensor, torch.Tensor]:

    distribution = torch.distributions.Categorical(
        logits=mask_logits(network(states), masks)
    )
    entropy = distribution.entropy().mean()
    policy_loss = -(distribution.log_prob(actions) * advantages).mean()

    return policy_loss - entropy_coef * entropy, entropy.detach()
