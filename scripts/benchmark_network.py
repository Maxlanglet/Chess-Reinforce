from loguru import logger
import torch
from torch import nn
import time

from chess_reinforce.environment.encoding import NUM_PLANES
from chess_reinforce.models.actor_critic import ActorCriticNetwork
from chess_reinforce.models.alphazero_network import AlphaZeroNetwork
from chess_reinforce.models.registry import MODEL_CLASSES

CANDIDATES = [
    ("actor_critic 4x64", lambda: ActorCriticNetwork(channels=64, num_layers=4)),
    ("alpha_zero 4x64", lambda: AlphaZeroNetwork(channels=64, num_layers=4)),
    ("alpha_zero 6x64", lambda: AlphaZeroNetwork(channels=64, num_layers=6)),
    ("alpha_zero 6x128", lambda: AlphaZeroNetwork(channels=128, num_layers=6)),
    ("alpha_zero 10x128", lambda: AlphaZeroNetwork(channels=128, num_layers=10)),
]


def positions_per_second(network: nn.Module, batch_size: int, device: torch.device, repeats: int = 200) -> float:
    network.eval()
    planes = torch.randn(batch_size, NUM_PLANES, 8, 8, device=device)
    with torch.no_grad():
        for _ in range(20):  # warm-up
            network(planes)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            network(planes)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return batch_size * repeats / (time.perf_counter() - start)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for name, network_class in CANDIDATES:
        network = network_class().to(device)
        parameters = sum(p.numel() for p in network.parameters())

        for batch_size in (1, 256):
            speed = positions_per_second(network, batch_size, device)
            logger.info("{:<12} | {:>9,} params | batch {:>3} | {:>10,.0f} positions/s", name, parameters, batch_size, speed)



if __name__=='__main__':
    main()
