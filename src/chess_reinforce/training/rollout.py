from dataclasses import dataclass

import chess
import numpy as np
import torch
from torch import nn

from chess_reinforce.agents.policy_agent import PolicyAgent
from chess_reinforce.agents.random_agent import RandomAgent
from chess_reinforce.algorithms.reinforce import agent_positions, compute_returns, outcome_for_agent
from chess_reinforce.evaluation.match import MatchResult
from chess_reinforce.game import play_game
from chess_reinforce.training.opponent_pool import Opponent, OpponentPool
from chess_reinforce.training.training_config import TrainConfig


@dataclass(frozen=True)
class Rollout:
    states: torch.Tensor
    masks: torch.Tensor
    actions: torch.Tensor
    returns: torch.Tensor
    outcomes: list[float]
    lengths: list[int]
    truncated: list[bool]
    results: dict[str, MatchResult]
    wins: int
    losses: int
    draws: int
    unfinished: int
    total_plies: int
    num_games: int

    @property
    def num_positions(self) -> int:
        return len(self.actions)

    @property
    def has_decisive_game(self) -> bool:
        return any(z != 0 for z in self.outcomes)


def collect_games(network: nn.Module, iteration: int, config: TrainConfig, device: torch.device, pool: OpponentPool | None = None) -> Rollout:

    all_states, all_masks, all_actions = [], [], []
    all_returns: list[float] = []
    all_outcomes: list[float] = []
    all_lengths: list[int] = []
    all_truncated: list[bool] = []
    results: dict[str, MatchResult] = {}
    wins = losses = draws = unfinished = total_plies = 0

    for game_number in range(config.games_per_iteration):
        agent_color = chess.WHITE if game_number % 2 == 0 else chess.BLACK

        seed = iteration * config.games_per_iteration + game_number  # unique and reproducable
        agent = PolicyAgent(network=network, greedy=False, seed=seed)
        opponent = pool.sample(agent, seed) if pool is not None else Opponent("random", RandomAgent(seed))
        white, black = (agent, opponent.agent) if agent_color == chess.WHITE else (opponent.agent, agent)
        record = play_game(white, black, max_plies=config.max_plies)

        # Turning the game into data
        z = outcome_for_agent(record, agent_color)

        if record.truncated:
            unfinished += 1
        elif z > 0:
            wins += 1
        elif z < 0:
            losses += 1
        else:
            draws += 1

        total_plies += record.num_plies
        results.setdefault(opponent.label, MatchResult("learner", opponent.label)).add(record, agent_is_white=agent_color == chess.WHITE)

        trajectories = [(agent_color, z)]
        if opponent.is_self:
            trajectories.append((not agent_color, -z))

        for color, color_z in trajectories:
            states, masks, actions = agent_positions(record, color)
            all_returns.extend(compute_returns(len(actions), color_z, config.gamma))
            all_states.append(states)
            all_masks.append(masks)
            all_actions.append(actions)
            all_lengths.append(len(actions))
            all_outcomes.append(color_z)
            all_truncated.append(record.truncated)

    # Stacking into a batch on the device
    batch_states = torch.from_numpy(np.concatenate(all_states)).to(device)
    batch_masks = torch.from_numpy(np.concatenate(all_masks)).to(device)
    batch_actions = torch.from_numpy(np.concatenate(all_actions)).to(device)
    batch_returns = torch.tensor(all_returns, dtype=torch.float32, device=device)

    return Rollout(
        states=batch_states,
        masks=batch_masks,
        actions=batch_actions,
        returns=batch_returns,
        outcomes=all_outcomes,
        lengths=all_lengths,
        truncated=all_truncated,
        wins=wins,
        losses=losses,
        draws=draws,
        unfinished=unfinished,
        total_plies=total_plies,
        num_games=config.games_per_iteration,
        results=results,
    )
