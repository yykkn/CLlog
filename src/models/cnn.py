from typing import Tuple

import torch
from torch import nn


class ConvBlock(nn.Module):
    """A basic convolutional block: Conv2d -> BatchNorm2d -> ReLU.

    This block is intentionally small and reusable for clarity and flexibility.
    """

    def __init__(self, in_channels: int, out_channels: int, *, kernel_size: int = 3, stride: int = 1, padding: int = 1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.layers(x)


class SimpleCNN(nn.Module):
    """A simple, strong baseline CNN suitable for MNIST and CIFAR-10.

    Architecture:
      (ConvBlock x2 -> MaxPool) x3  -> GlobalAvgPool -> Linear

    Parameters
    ----------
    in_channels: number of input channels (1 for MNIST, 3 for CIFAR-10)
    num_classes: number of output classes
    base_channels: width multiplier for the network (controls capacity)
    dropout_p: dropout probability applied before classifier
    """

    def __init__(
        self,
        *,
        in_channels: int,
        num_classes: int,
        base_channels: int = 32,
        dropout_p: float = 0.1,
    ) -> None:
        super().__init__()

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.stem = ConvBlock(in_channels, c1)

        self.block1 = nn.Sequential(
            ConvBlock(c1, c1),
            ConvBlock(c1, c1),
            nn.MaxPool2d(kernel_size=2),
        )

        self.block2 = nn.Sequential(
            ConvBlock(c1, c2),
            ConvBlock(c2, c2),
            nn.MaxPool2d(kernel_size=2),
        )

        self.block3 = nn.Sequential(
            ConvBlock(c2, c3),
            ConvBlock(c3, c3),
            nn.MaxPool2d(kernel_size=2),
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(output_size=(1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout_p),
            nn.Linear(c3, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        logits = self.head(x)
        return logits


def build_cnn_for_dataset(dataset_name: str, num_classes: int | None = None, base_channels: int = 32, dropout_p: float = 0.1) -> Tuple[SimpleCNN, int]:
    """Factory that builds a `SimpleCNN` with appropriate `in_channels` and `num_classes`.

    Returns model and expected input channels.
    """
    name = dataset_name.lower()
    if name in {"mnist", "fashionmnist", "fmnist"}:
        in_channels = 1
        inferred_num_classes = 10
    elif name in {"cifar10"}:
        in_channels = 3
        inferred_num_classes = 10
    elif name in {"cifar100"}:
        in_channels = 3
        inferred_num_classes = 100
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    final_num_classes = num_classes if num_classes is not None else inferred_num_classes
    model = SimpleCNN(in_channels=in_channels, num_classes=final_num_classes, base_channels=base_channels, dropout_p=dropout_p)
    return model, in_channels
