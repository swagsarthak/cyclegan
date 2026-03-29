from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import UnpairedImageDataset, build_eval_transform, build_train_transform
from .metrics import mse
from .models import NLayerDiscriminator, ResnetGenerator
from .replay_buffer import ImagePool
from .utils import (
    append_csv_row,
    autocast_context,
    denormalize,
    ensure_dir,
    get_device,
    save_json,
    save_sample_grid,
    set_seed,
)

def _matched_reference_pairs(root: Path) -> list[tuple[Path, Path]]:
    if not root.exists():
        return []

    if (root / "val" / "night").exists() and (root / "val" / "day").exists():
        night_dir = root / "val" / "night"
        day_dir = root / "val" / "day"
    elif (root / "night").exists() and (root / "day").exists():
        night_dir = root / "night"
        day_dir = root / "day"
    else:
        return []

    day_by_stem = {path.stem: path for path in day_dir.rglob("*") if path.is_file()}
    pairs = []
    for night_path in sorted(path for path in night_dir.rglob("*") if path.is_file()):
        reference = day_by_stem.get(night_path.stem)
        if reference is not None:
            pairs.append((night_path, reference))
    return pairs


def _explicit_reference_pair(config: dict[str, Any]) -> list[tuple[Path, Path]]:
    evaluation_config = config["evaluation"]
    night_image = evaluation_config.get("effectiveness_night_image")
    day_image = evaluation_config.get("effectiveness_day_image")

    if not night_image and not day_image:
        return []
    if not night_image or not day_image:
        raise ValueError(
            "Both evaluation.effectiveness_night_image and evaluation.effectiveness_day_image must be set together."
        )

    night_path = Path(night_image)
    day_path = Path(day_image)
    if not night_path.exists():
        raise FileNotFoundError(f"Configured effectiveness night image was not found: {night_path}")
    if not day_path.exists():
        raise FileNotFoundError(f"Configured effectiveness day image was not found: {day_path}")
    return [(night_path, day_path)]


class CycleGANTrainer:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.device = get_device()
        self.train_config = config["train"]
        self.model_config = config["model"]
        self.output_config = config["output"]
        self.processed_root = Path(config["data"]["processed_root"])
        self.checkpoints_dir = ensure_dir(self.output_config["checkpoints_dir"])
        self.samples_dir = ensure_dir(self.output_config["samples_dir"])
        self.reports_dir = ensure_dir(self.output_config["reports_dir"])
        self.history_path = self.reports_dir / "train_history.csv"
        self.summary_path = self.reports_dir / "train_summary.json"

        set_seed(config["seed"])
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        self.train_loader, self.val_loader = self._build_dataloaders()
        self.eval_transform = build_eval_transform(config)
        self.paired_val_pairs = self._resolve_paired_validation_pairs()

        self.G_AB = ResnetGenerator(
            base_channels=self.model_config["generator_channels"],
            num_res_blocks=self.model_config["num_res_blocks"],
        ).to(self.device)
        self.G_BA = ResnetGenerator(
            base_channels=self.model_config["generator_channels"],
            num_res_blocks=self.model_config["num_res_blocks"],
        ).to(self.device)
        self.D_A = NLayerDiscriminator(base_channels=self.model_config["discriminator_channels"]).to(self.device)
        self.D_B = NLayerDiscriminator(base_channels=self.model_config["discriminator_channels"]).to(self.device)

        self.criterion_gan = nn.MSELoss()
        self.criterion_cycle = nn.L1Loss()
        self.criterion_identity = nn.L1Loss()

        lr = self.train_config["learning_rate"]
        beta1, beta2 = self.train_config["betas"]
        self.optimizer_G = Adam(
            list(self.G_AB.parameters()) + list(self.G_BA.parameters()),
            lr=lr,
            betas=(beta1, beta2),
        )
        self.optimizer_D_A = Adam(self.D_A.parameters(), lr=lr, betas=(beta1, beta2))
        self.optimizer_D_B = Adam(self.D_B.parameters(), lr=lr, betas=(beta1, beta2))
        self.base_learning_rates = {
            "G": lr,
            "D_A": lr,
            "D_B": lr,
        }

        self.fake_A_pool = ImagePool(self.train_config["pool_size"])
        self.fake_B_pool = ImagePool(self.train_config["pool_size"])

        self.amp_enabled = bool(self.train_config["amp"] and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.block_interval = max(1, int(self.train_config["save_best_every"]))
        self.current_block_best_path = self.checkpoints_dir / "current_block_best.pt"
        self.block_start_epoch = 1
        self.block_best_metric = math.inf
        self.block_best_epoch = 0
        self.block_best_metrics: dict[str, Any] | None = None
        self.block_winners: list[dict[str, Any]] = []

        self.best_metric = math.inf
        self.best_metric_name = "paired_mse" if self.paired_val_pairs else "cycle_identity_proxy"
        self.best_epoch = 0
        self.start_epoch = 1

        self.fixed_val_batch = next(iter(self.val_loader), None)
        self._maybe_resume()
        if self.start_epoch == 1 and self.block_best_epoch == 0:
            self._reset_block_tracking(1)

    def _build_dataloaders(self) -> tuple[DataLoader, DataLoader]:
        train_transform = build_train_transform(self.config)
        eval_transform = build_eval_transform(self.config)

        train_dataset = UnpairedImageDataset(
            self.processed_root / "train" / "night",
            self.processed_root / "train" / "day",
            transform=train_transform,
            serial_batches=False,
        )
        val_dataset = UnpairedImageDataset(
            self.processed_root / "val" / "night",
            self.processed_root / "val" / "day",
            transform=eval_transform,
            serial_batches=True,
        )

        num_workers = int(self.train_config["num_workers"])
        loader_kwargs = {
            "num_workers": num_workers,
            "pin_memory": self.device.type == "cuda",
            "persistent_workers": num_workers > 0,
        }

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.train_config["batch_size"],
            shuffle=True,
            **loader_kwargs,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            **loader_kwargs,
        )
        return train_loader, val_loader

    def _resolve_paired_validation_pairs(self) -> list[tuple[Path, Path]]:
        explicit_pair = _explicit_reference_pair(self.config)
        if explicit_pair:
            return explicit_pair

        paired_root = self.config["evaluation"]["paired_reference_root"]
        if not paired_root:
            return []
        return _matched_reference_pairs(Path(paired_root))

    def _maybe_resume(self) -> None:
        resume_path = self.train_config.get("resume_checkpoint")
        if not resume_path:
            return

        checkpoint_path = Path(resume_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.G_AB.load_state_dict(checkpoint["G_AB"])
        self.G_BA.load_state_dict(checkpoint["G_BA"])
        self.D_A.load_state_dict(checkpoint["D_A"])
        self.D_B.load_state_dict(checkpoint["D_B"])
        self.optimizer_G.load_state_dict(checkpoint["optimizer_G"])
        self.optimizer_D_A.load_state_dict(checkpoint["optimizer_D_A"])
        self.optimizer_D_B.load_state_dict(checkpoint["optimizer_D_B"])
        self.best_metric = checkpoint.get("best_metric", math.inf)
        self.best_metric_name = checkpoint.get("best_metric_name", self.best_metric_name)
        self.best_epoch = checkpoint.get("best_epoch", 0)
        self.start_epoch = checkpoint["epoch"] + 1
        if "block_start_epoch" in checkpoint:
            self.block_start_epoch = checkpoint.get("block_start_epoch", self._block_start_for_epoch(self.start_epoch))
            self.block_best_metric = checkpoint.get("block_best_metric", math.inf)
            self.block_best_epoch = checkpoint.get("block_best_epoch", 0)
            self.block_best_metrics = checkpoint.get("block_best_metrics")
            self.block_winners = checkpoint.get("block_winners", [])
        else:
            self._reset_block_tracking(self._block_start_for_epoch(self.start_epoch))

    def _gan_target(self, prediction: torch.Tensor, is_real: bool) -> torch.Tensor:
        return torch.ones_like(prediction) if is_real else torch.zeros_like(prediction)

    def _save_checkpoint(self, filename: str, epoch: int, metrics: dict[str, float]) -> Path:
        path = self.checkpoints_dir / filename
        payload = {
            "epoch": epoch,
            "best_metric": self.best_metric,
            "best_metric_name": self.best_metric_name,
            "best_epoch": self.best_epoch,
            "metrics": metrics,
            "config": self.config,
            "G_AB": self.G_AB.state_dict(),
            "G_BA": self.G_BA.state_dict(),
            "D_A": self.D_A.state_dict(),
            "D_B": self.D_B.state_dict(),
            "optimizer_G": self.optimizer_G.state_dict(),
            "optimizer_D_A": self.optimizer_D_A.state_dict(),
            "optimizer_D_B": self.optimizer_D_B.state_dict(),
            "block_interval": self.block_interval,
            "block_start_epoch": self.block_start_epoch,
            "block_best_metric": self.block_best_metric,
            "block_best_epoch": self.block_best_epoch,
            "block_best_metrics": self.block_best_metrics,
            "block_winners": self.block_winners,
        }
        torch.save(payload, path)
        return path

    def _block_start_for_epoch(self, epoch: int) -> int:
        return ((epoch - 1) // self.block_interval) * self.block_interval + 1

    def _block_end_for_start(self, block_start: int, total_epochs: int) -> int:
        return min(block_start + self.block_interval - 1, total_epochs)

    def _reset_block_tracking(self, block_start: int) -> None:
        self.block_start_epoch = block_start
        self.block_best_metric = math.inf
        self.block_best_epoch = 0
        self.block_best_metrics = None
        if self.current_block_best_path.exists():
            self.current_block_best_path.unlink()

    def _update_block_best(self, epoch: int, metrics_row: dict[str, Any]) -> None:
        selection_metric = metrics_row.get("selection_metric")
        if selection_metric is None:
            return
        if float(selection_metric) < self.block_best_metric:
            self.block_best_metric = float(selection_metric)
            self.block_best_epoch = epoch
            self.block_best_metrics = dict(metrics_row)
            self._save_checkpoint(self.current_block_best_path.name, epoch, metrics_row)

    def _finalize_block_winner(self, total_epochs: int) -> Path | None:
        if self.block_best_epoch == 0 or not self.current_block_best_path.exists():
            return None

        block_end_epoch = self._block_end_for_start(self.block_start_epoch, total_epochs)
        winner_entry = {
            "block_start_epoch": self.block_start_epoch,
            "block_end_epoch": block_end_epoch,
            "winner_epoch": self.block_best_epoch,
            "selection_metric": self.block_best_metric,
            "selection_metric_name": self.block_best_metrics["selection_metric_name"] if self.block_best_metrics else None,
        }
        self.block_winners = [
            entry for entry in self.block_winners if entry["block_start_epoch"] != self.block_start_epoch
        ]
        self.block_winners.append(winner_entry)

        payload = torch.load(self.current_block_best_path, map_location="cpu")
        payload["best_metric"] = self.best_metric
        payload["best_metric_name"] = self.best_metric_name
        payload["best_epoch"] = self.best_epoch
        payload["block_winners"] = self.block_winners
        payload["block_start_epoch"] = self.block_start_epoch
        payload["block_best_metric"] = self.block_best_metric
        payload["block_best_epoch"] = self.block_best_epoch
        payload["block_best_metrics"] = self.block_best_metrics

        final_path = self.checkpoints_dir / f"epoch_{self.block_best_epoch:03d}.pt"
        torch.save(payload, final_path)
        self.current_block_best_path.unlink(missing_ok=True)
        return final_path

    def _learning_rate_scale(self, epoch: int) -> float:
        decay_start = self.train_config["decay_start_epoch"]
        total_epochs = self.train_config["epochs"]
        if epoch < decay_start:
            return 1.0
        decay_window = max(total_epochs - decay_start, 1)
        return max(0.0, 1.0 - ((epoch - decay_start + 1) / decay_window))

    def _update_learning_rates(self, epoch: int) -> None:
        scale = self._learning_rate_scale(epoch)
        for optimizer_name, optimizer in (
            ("G", self.optimizer_G),
            ("D_A", self.optimizer_D_A),
            ("D_B", self.optimizer_D_B),
        ):
            for group in optimizer.param_groups:
                group["lr"] = self.base_learning_rates[optimizer_name] * scale

    def _save_visuals(self, epoch: int) -> None:
        if self.fixed_val_batch is None:
            return

        real_A = self.fixed_val_batch["A"].to(self.device)
        real_B = self.fixed_val_batch["B"].to(self.device)
        with torch.no_grad():
            fake_B = self.G_AB(real_A)
            rec_A = self.G_BA(fake_B)
            fake_A = self.G_BA(real_B)
            rec_B = self.G_AB(fake_A)

        images = [
            real_A[: min(4, real_A.size(0))],
            fake_B[: min(4, fake_B.size(0))],
            rec_A[: min(4, rec_A.size(0))],
            real_B[: min(4, real_B.size(0))],
            fake_A[: min(4, fake_A.size(0))],
            rec_B[: min(4, rec_B.size(0))],
        ]
        save_sample_grid(
            self.samples_dir / f"epoch_{epoch:03d}.png",
            images=images,
            nrow=min(4, real_A.size(0)),
            labels=["real_night", "fake_day", "reconstructed_night", "real_day", "fake_night", "reconstructed_day"],
        )

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.G_AB.train()
        self.G_BA.train()
        self.D_A.train()
        self.D_B.train()

        running = {
            "loss_G": 0.0,
            "loss_D_A": 0.0,
            "loss_D_B": 0.0,
            "loss_cycle": 0.0,
            "loss_identity": 0.0,
        }

        progress = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.train_config['epochs']}", leave=False)
        max_batches = self.train_config.get("max_train_batches")
        steps = 0

        for step, batch in enumerate(progress, start=1):
            real_A = batch["A"].to(self.device, non_blocking=True)
            real_B = batch["B"].to(self.device, non_blocking=True)

            self.optimizer_G.zero_grad(set_to_none=True)
            with autocast_context(self.device, self.amp_enabled):
                fake_B = self.G_AB(real_A)
                rec_A = self.G_BA(fake_B)
                fake_A = self.G_BA(real_B)
                rec_B = self.G_AB(fake_A)

                idt_A = self.G_BA(real_A)
                idt_B = self.G_AB(real_B)

                loss_idt_A = self.criterion_identity(idt_A, real_A) * self.train_config["lambda_identity"]
                loss_idt_B = self.criterion_identity(idt_B, real_B) * self.train_config["lambda_identity"]
                loss_identity = loss_idt_A + loss_idt_B

                pred_fake_B = self.D_B(fake_B)
                pred_fake_A = self.D_A(fake_A)
                loss_gan_AB = self.criterion_gan(pred_fake_B, self._gan_target(pred_fake_B, True))
                loss_gan_BA = self.criterion_gan(pred_fake_A, self._gan_target(pred_fake_A, True))

                loss_cycle_A = self.criterion_cycle(rec_A, real_A) * self.train_config["lambda_cycle"]
                loss_cycle_B = self.criterion_cycle(rec_B, real_B) * self.train_config["lambda_cycle"]
                loss_cycle = loss_cycle_A + loss_cycle_B
                loss_G = loss_gan_AB + loss_gan_BA + loss_cycle + loss_identity

            self.scaler.scale(loss_G).backward()
            self.scaler.step(self.optimizer_G)

            self.optimizer_D_A.zero_grad(set_to_none=True)
            with autocast_context(self.device, self.amp_enabled):
                fake_A_buffer = self.fake_A_pool.query(fake_A)
                pred_real_A = self.D_A(real_A)
                pred_fake_A = self.D_A(fake_A_buffer)
                loss_D_A_real = self.criterion_gan(pred_real_A, self._gan_target(pred_real_A, True))
                loss_D_A_fake = self.criterion_gan(pred_fake_A, self._gan_target(pred_fake_A, False))
                loss_D_A = 0.5 * (loss_D_A_real + loss_D_A_fake)

            self.scaler.scale(loss_D_A).backward()
            self.scaler.step(self.optimizer_D_A)

            self.optimizer_D_B.zero_grad(set_to_none=True)
            with autocast_context(self.device, self.amp_enabled):
                fake_B_buffer = self.fake_B_pool.query(fake_B)
                pred_real_B = self.D_B(real_B)
                pred_fake_B = self.D_B(fake_B_buffer)
                loss_D_B_real = self.criterion_gan(pred_real_B, self._gan_target(pred_real_B, True))
                loss_D_B_fake = self.criterion_gan(pred_fake_B, self._gan_target(pred_fake_B, False))
                loss_D_B = 0.5 * (loss_D_B_real + loss_D_B_fake)

            self.scaler.scale(loss_D_B).backward()
            self.scaler.step(self.optimizer_D_B)
            self.scaler.update()

            running["loss_G"] += float(loss_G.item())
            running["loss_D_A"] += float(loss_D_A.item())
            running["loss_D_B"] += float(loss_D_B.item())
            running["loss_cycle"] += float(loss_cycle.item())
            running["loss_identity"] += float(loss_identity.item())
            steps = step

            if step % self.train_config["log_interval"] == 0:
                progress.set_postfix(
                    G=f"{loss_G.item():.3f}",
                    D_A=f"{loss_D_A.item():.3f}",
                    D_B=f"{loss_D_B.item():.3f}",
                )

            if max_batches and step >= max_batches:
                break

        if steps == 0:
            raise RuntimeError("Training loader produced zero batches.")

        averaged = {key: value / steps for key, value in running.items()}
        averaged["epoch"] = epoch
        return averaged

    def _run_unpaired_validation(self) -> dict[str, float]:
        self.G_AB.eval()
        self.G_BA.eval()

        cycle_total = 0.0
        identity_total = 0.0
        count = 0
        max_batches = self.train_config["max_val_batches"]

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader, start=1):
                real_A = batch["A"].to(self.device, non_blocking=True)
                real_B = batch["B"].to(self.device, non_blocking=True)

                fake_B = self.G_AB(real_A)
                rec_A = self.G_BA(fake_B)
                fake_A = self.G_BA(real_B)
                rec_B = self.G_AB(fake_A)
                idt_A = self.G_BA(real_A)
                idt_B = self.G_AB(real_B)

                cycle_loss = self.criterion_cycle(rec_A, real_A) + self.criterion_cycle(rec_B, real_B)
                identity_loss = self.criterion_identity(idt_A, real_A) + self.criterion_identity(idt_B, real_B)

                cycle_total += float(cycle_loss.item())
                identity_total += float(identity_loss.item())
                count += 1

                if max_batches and batch_idx >= max_batches:
                    break

        if count == 0:
            raise RuntimeError("Validation loader produced zero batches.")

        cycle_avg = cycle_total / count
        identity_avg = identity_total / count
        selection_metric = cycle_avg + (0.5 * identity_avg)
        return {
            "val_cycle_l1": cycle_avg,
            "val_identity_l1": identity_avg,
            "selection_metric": selection_metric,
            "selection_metric_name": "cycle_identity_proxy",
        }

    def _run_paired_validation(self) -> dict[str, float]:
        self.G_AB.eval()
        total_mse = 0.0
        count = 0

        with torch.no_grad():
            for night_path, day_path in self.paired_val_pairs:
                input_tensor = self.eval_transform(Image.open(night_path).convert("RGB")).unsqueeze(0).to(self.device)
                reference_tensor = self.eval_transform(Image.open(day_path).convert("RGB")).unsqueeze(0).to(self.device)
                fake_day = self.G_AB(input_tensor)
                total_mse += mse(denormalize(fake_day), denormalize(reference_tensor))
                count += 1

        if count == 0:
            return self._run_unpaired_validation()

        mean_mse = total_mse / count
        return {
            "val_mse": mean_mse,
            "selection_metric": mean_mse,
            "selection_metric_name": "paired_mse",
        }

    def _run_validation(self) -> dict[str, float]:
        if self.paired_val_pairs:
            return self._run_paired_validation()
        return self._run_unpaired_validation()

    def train(self) -> dict[str, Any]:
        total_epochs = self.train_config["epochs"]
        sample_interval = max(1, int(self.train_config["sample_interval"]))

        for epoch in range(self.start_epoch, total_epochs + 1):
            train_metrics = self._train_epoch(epoch)
            metrics_row = {
                "epoch": epoch,
                "train_loss_G": train_metrics["loss_G"],
                "train_loss_D_A": train_metrics["loss_D_A"],
                "train_loss_D_B": train_metrics["loss_D_B"],
                "train_loss_cycle": train_metrics["loss_cycle"],
                "train_loss_identity": train_metrics["loss_identity"],
                "lr_G": self.optimizer_G.param_groups[0]["lr"],
                "lr_D_A": self.optimizer_D_A.param_groups[0]["lr"],
                "lr_D_B": self.optimizer_D_B.param_groups[0]["lr"],
                "val_cycle_l1": None,
                "val_identity_l1": None,
                "val_mse": None,
                "selection_metric": None,
                "selection_metric_name": None,
            }

            val_metrics = self._run_validation()
            metrics_row.update(val_metrics)
            selection_metric = float(val_metrics["selection_metric"])
            self.best_metric_name = str(val_metrics["selection_metric_name"])

            self._update_block_best(epoch, metrics_row)

            if selection_metric < self.best_metric:
                self.best_metric = selection_metric
                self.best_epoch = epoch
                self._save_checkpoint("best.pt", epoch, metrics_row)

            if epoch % sample_interval == 0 or epoch == total_epochs:
                self._save_visuals(epoch)

            block_end_epoch = self._block_end_for_start(self.block_start_epoch, total_epochs)
            if epoch == block_end_epoch:
                self._finalize_block_winner(total_epochs)
                if epoch < total_epochs:
                    self._reset_block_tracking(epoch + 1)

            self._save_checkpoint("latest.pt", epoch, metrics_row)
            append_csv_row(self.history_path, metrics_row)
            self._update_learning_rates(epoch)

        best_checkpoint = self.checkpoints_dir / "best.pt"
        latest_checkpoint = self.checkpoints_dir / "latest.pt"
        if not best_checkpoint.exists() and latest_checkpoint.exists():
            shutil.copy2(latest_checkpoint, best_checkpoint)
            if self.best_epoch == 0:
                self.best_epoch = total_epochs
                self.best_metric = float("nan")
                self.best_metric_name = "latest_fallback"

        summary = {
            "best_epoch": self.best_epoch,
            "best_metric": self.best_metric,
            "best_metric_name": self.best_metric_name,
            "latest_checkpoint": str(latest_checkpoint),
            "best_checkpoint": str(best_checkpoint),
            "block_winners": self.block_winners,
        }
        save_json(summary, self.summary_path)
        return summary
