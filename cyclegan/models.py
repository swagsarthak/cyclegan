from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn


def init_weights(module: nn.Module, gain: float = 0.02) -> None:
    classname = module.__class__.__name__
    if hasattr(module, "weight") and ("Conv" in classname or "Linear" in classname):
        nn.init.normal_(module.weight.data, 0.0, gain)
        if getattr(module, "bias", None) is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif "BatchNorm2d" in classname or "InstanceNorm2d" in classname:
        if getattr(module, "weight", None) is not None:
            nn.init.normal_(module.weight.data, 1.0, gain)
        if getattr(module, "bias", None) is not None:
            nn.init.constant_(module.bias.data, 0.0)


class ResnetBlock(nn.Module):
    def __init__(self, dim: int, norm_layer: nn.Module) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=0, bias=False),
            norm_layer(dim),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=0, bias=False),
            norm_layer(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResnetGenerator(nn.Module):
    def __init__(
        self,
        input_channels: int = 3,
        output_channels: int = 3,
        base_channels: int = 64,
        num_res_blocks: int = 9,
    ) -> None:
        super().__init__()
        norm_layer = partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)

        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, base_channels, kernel_size=7, padding=0, bias=False),
            norm_layer(base_channels),
            nn.ReLU(inplace=True),
        ]

        channels = base_channels
        for _ in range(2):
            layers.extend(
                [
                    nn.Conv2d(channels, channels * 2, kernel_size=3, stride=2, padding=1, bias=False),
                    norm_layer(channels * 2),
                    nn.ReLU(inplace=True),
                ]
            )
            channels *= 2

        for _ in range(num_res_blocks):
            layers.append(ResnetBlock(channels, norm_layer))

        for _ in range(2):
            layers.extend(
                [
                    nn.ConvTranspose2d(
                        channels,
                        channels // 2,
                        kernel_size=3,
                        stride=2,
                        padding=1,
                        output_padding=1,
                        bias=False,
                    ),
                    norm_layer(channels // 2),
                    nn.ReLU(inplace=True),
                ]
            )
            channels //= 2

        layers.extend(
            [
                nn.ReflectionPad2d(3),
                nn.Conv2d(channels, output_channels, kernel_size=7, padding=0),
                nn.Tanh(),
            ]
        )

        self.model = nn.Sequential(*layers)
        self.apply(init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class NLayerDiscriminator(nn.Module):
    def __init__(self, input_channels: int = 3, base_channels: int = 64, num_layers: int = 3) -> None:
        super().__init__()
        norm_layer = partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)

        layers: list[nn.Module] = [
            nn.Conv2d(input_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        channels = base_channels
        for layer_idx in range(1, num_layers):
            next_channels = min(base_channels * (2**layer_idx), 512)
            layers.extend(
                [
                    nn.Conv2d(channels, next_channels, kernel_size=4, stride=2, padding=1, bias=False),
                    norm_layer(next_channels),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            channels = next_channels

        next_channels = min(channels * 2, 512)
        layers.extend(
            [
                nn.Conv2d(channels, next_channels, kernel_size=4, stride=1, padding=1, bias=False),
                norm_layer(next_channels),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(next_channels, 1, kernel_size=4, stride=1, padding=1),
            ]
        )

        self.model = nn.Sequential(*layers)
        self.apply(init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
