from torch import nn

from chess_reinforce.environment.encoding import NUM_PLANES


def conv_layers(channels: int, num_layers: int) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(NUM_PLANES, channels, kernel_size=3, padding=1),
        nn.ReLU(),
    ]
    for _ in range(num_layers - 1):
        layers += [
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        ]

    body = nn.Sequential(*layers)

    return body


def conv_bn_relu(in_dim: int, out_dim: int, kernel: int):
    return nn.Sequential(
        nn.Conv2d(in_dim, out_dim, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_dim),
        nn.ReLU(),
    )
