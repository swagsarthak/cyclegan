from __future__ import annotations

import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def _image_files(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(
        [
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
    )


def build_train_transform(config: dict) -> transforms.Compose:
    train_config = config["train"]
    return transforms.Compose(
        [
            transforms.Resize(
                (train_config["load_height"], train_config["load_width"]),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.RandomCrop((train_config["image_height"], train_config["image_width"])),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


def build_eval_transform(config: dict) -> transforms.Compose:
    train_config = config["train"]
    return transforms.Compose(
        [
            transforms.Resize(
                (train_config["image_height"], train_config["image_width"]),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )


class UnpairedImageDataset(Dataset):
    def __init__(
        self,
        root_a: str | Path,
        root_b: str | Path,
        transform,
        serial_batches: bool = False,
    ) -> None:
        self.paths_a = _image_files(root_a)
        self.paths_b = _image_files(root_b)
        if not self.paths_a:
            raise ValueError(f"No images found in domain A: {root_a}")
        if not self.paths_b:
            raise ValueError(f"No images found in domain B: {root_b}")

        self.transform = transform
        self.serial_batches = serial_batches

    def __len__(self) -> int:
        return max(len(self.paths_a), len(self.paths_b))

    def __getitem__(self, index: int) -> dict:
        path_a = self.paths_a[index % len(self.paths_a)]
        if self.serial_batches:
            path_b = self.paths_b[index % len(self.paths_b)]
        else:
            path_b = random.choice(self.paths_b)

        image_a = self.transform(Image.open(path_a).convert("RGB"))
        image_b = self.transform(Image.open(path_b).convert("RGB"))
        return {
            "A": image_a,
            "B": image_b,
            "A_path": str(path_a),
            "B_path": str(path_b),
        }


class SingleDomainImageDataset(Dataset):
    def __init__(self, root: str | Path, transform) -> None:
        self.paths = _image_files(root)
        if not self.paths:
            raise ValueError(f"No images found in: {root}")
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        path = self.paths[index]
        image = self.transform(Image.open(path).convert("RGB"))
        return {"image": image, "path": str(path)}
