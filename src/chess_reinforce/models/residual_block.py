from torch import nn


class ResidualBlockError(Exception):
    pass


class ResNetInitError(ResidualBlockError):
    pass


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()

        if channels < 1:
            raise ResNetInitError(f"Expected channels >= 1, got {channels}.")

        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU()

    def forward(self, x):
        skip = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)

        x = x + skip

        return self.relu(x)
