from __future__ import annotations

import random

import torch


class ImagePool:
    """Replay buffer from the original CycleGAN implementation."""

    def __init__(self, pool_size: int) -> None:
        self.pool_size = pool_size
        self.images: list[torch.Tensor] = []

    def query(self, images: torch.Tensor) -> torch.Tensor:
        if self.pool_size <= 0:
            return images

        queried = []
        for image in images:
            image = image.detach().unsqueeze(0)
            if len(self.images) < self.pool_size:
                self.images.append(image)
                queried.append(image)
                continue

            if random.random() > 0.5:
                index = random.randrange(len(self.images))
                queried.append(self.images[index].clone())
                self.images[index] = image
            else:
                queried.append(image)

        return torch.cat(queried, dim=0)
