from __future__ import annotations

import math

import torch


def mse(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.mean((prediction - target) ** 2).item())


def rmse_from_mse(value: float) -> float:
    return math.sqrt(max(value, 0.0))


def psnr_from_mse(value: float, max_value: float = 1.0) -> float:
    if value <= 0.0:
        return float("inf")
    return 20.0 * math.log10(max_value / math.sqrt(value))
