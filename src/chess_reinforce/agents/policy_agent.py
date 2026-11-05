import chess
import torch

from chess_reinforce.environment.encoding import (
    encode_board,
    index_to_move,
    legal_mask,
)
from chess_reinforce.models.actor_critic import ActorCriticNetwork
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.models.policy_network import PolicyNetwork, mask_logits

type PolicyModel = PolicyNetwork | ActorCriticNetwork | AlphaZeroNetwork


class PolicyAgent:
    def __init__(self, network: PolicyModel, greedy: bool = False, seed: int | None = None) -> None:
        self._network = network
        self._greedy = greedy
        self._device = next(network.parameters()).device
        self._generator = torch.Generator(device=self._device)
        if seed is not None:
            self._generator.manual_seed(seed)

    def select_action(self, board: chess.Board) -> chess.Move:
        planes = torch.from_numpy(encode_board(board)).unsqueeze(0).to(self._device)
        mask = torch.from_numpy(legal_mask(board)).unsqueeze(0).to(self._device)

        with torch.no_grad():
            logits = mask_logits(self._network.policy_logits(planes), mask)

            if self._greedy:
                index = logits.argmax(dim=1)

            else:
                probs = torch.softmax(logits, dim=1)
                index = torch.multinomial(probs, num_samples=1, generator=self._generator)

        return index_to_move(int(index.item()), board)
