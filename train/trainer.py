from __future__ import annotations

import json
import logging
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from core.metrics import ConfusionMatrix


class Trainer:
    """Train a model that owns its objective via compute_loss.

    Validation reports loss plus pixel accuracy / mean accuracy / mIoU when num_classes
    is given. Early stopping and best-checkpoint selection follow `monitor`
    ("miou" or "val_loss"). Training can resume via state_dict / load_state_dict.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: LRScheduler | None,
        device: torch.device,
        max_grad_norm: float | None = None,
        autocast_dtype: torch.dtype | None = None,
        patience: int | None = 5,
        min_delta: float = 1e-3,
        num_classes: int | None = None,
        monitor: str = "miou",
    ):
        """
        :param optimizer: optimizer used for parameter updates
        :param scheduler: optional LR scheduler stepped once per batch
        :param device: device used for training and validation
        :param max_grad_norm: if set, clip the gradient norm to this value before each step
        :param autocast_dtype: if set, run the forward under autocast in this dtype
            (weights stay fp32). Use torch.bfloat16 for bf16 mixed precision.
        :param patience: stop after this many epochs without improvement of the monitored
            metric; None disables early stopping
        :param min_delta: minimum improvement of the monitored metric
        :param num_classes: if set, validation also computes segmentation metrics
        :param monitor: "miou" (needs num_classes) or "val_loss"
        """
        if patience is not None and patience < 1:
            raise ValueError(f"patience must be >= 1 or None, got {patience}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        if monitor not in ("miou", "val_loss"):
            raise ValueError(f"monitor must be miou or val_loss, got {monitor!r}")
        if monitor == "miou" and num_classes is None:
            raise ValueError("monitor='miou' requires num_classes")
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.max_grad_norm = max_grad_norm
        self.autocast_dtype = autocast_dtype
        self.patience = patience
        self.min_delta = min_delta
        self.num_classes = num_classes
        self.monitor = monitor
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.best_score = float("-inf")  # monitored metric, higher is better
        self.epochs_without_improvement = 0
        self.cum_train_samples = 0
        self.cum_time_sec = 0.0
        self.history: list[dict[str, Any]] = []

    # ---- checkpointing -------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        """Trainer progress (not model/optimizer/scheduler; save those alongside)."""
        return {
            "epoch": self.epoch,
            "best_val_loss": self.best_val_loss,
            "best_score": self.best_score,
            "epochs_without_improvement": self.epochs_without_improvement,
            "cum_train_samples": self.cum_train_samples,
            "cum_time_sec": self.cum_time_sec,
            "history": self.history,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore progress; the next __call__ continues from the saved epoch."""
        self.epoch = int(state["epoch"])
        self.best_val_loss = float(state["best_val_loss"])
        self.best_score = float(state["best_score"])
        self.epochs_without_improvement = int(state["epochs_without_improvement"])
        self.cum_train_samples = int(state["cum_train_samples"])
        self.cum_time_sec = float(state["cum_time_sec"])
        self.history = list(state["history"])

    # ---- loop ----------------------------------------------------------------------

    def _autocast(self):
        if self.autocast_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)

    def __call__(
        self,
        model: torch.nn.Module,
        train_data: DataLoader,
        val_data: DataLoader,
        epochs: int,
        model_save: Callable[[torch.nn.Module], None] | None = None,
        epoch_end: Callable[[torch.nn.Module], None] | None = None,
        metrics_path: str | Path | None = None,
        **model_kwargs: Any,
    ) -> float:
        """
        Train model and validate after each epoch. Continues from self.epoch, so a trainer
        restored with load_state_dict resumes where it stopped (epochs is the total).

        :param model: model with compute_loss
        :param train_data: training dataloader
        :param val_data: validation dataloader
        :param epochs: total number of epochs
        :param model_save: called when the monitored metric improves
        :param epoch_end: called after every epoch (after history/best are updated)
        :param metrics_path: if set, rewrite epoch metrics JSON after each epoch
        :param model_kwargs: forwarded to model.compute_loss
        :return: best validation loss
        """
        num_params = sum(p.numel() for p in model.parameters())
        on_cuda = self.device.type == "cuda" and torch.cuda.is_available()

        model.to(self.device)
        for epoch in range(self.epoch, epochs):
            self.epoch = epoch + 1
            if on_cuda:
                torch.cuda.reset_peak_memory_stats(self.device)
            t0 = time.perf_counter()
            train_loss, train_samples = self.train_epoch(
                model, train_data, model_kwargs
            )
            val_loss, val_metrics = self.validate(model, val_data, model_kwargs)
            epoch_time_sec = time.perf_counter() - t0

            samples_per_sec = (
                train_samples / epoch_time_sec if epoch_time_sec > 0 else 0.0
            )
            self.cum_train_samples += train_samples
            self.cum_time_sec += epoch_time_sec
            peak_mem_bytes = (
                torch.cuda.max_memory_allocated(self.device) if on_cuda else None
            )

            self.best_val_loss = min(self.best_val_loss, val_loss)
            score = val_metrics["miou"] if self.monitor == "miou" else -val_loss
            if score > self.best_score + self.min_delta:
                self.best_score = score
                self.epochs_without_improvement = 0
                if model_save is not None:
                    model_save(model)
            else:
                self.epochs_without_improvement += 1

            entry: dict[str, Any] = {
                "epoch": self.epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "epoch_time_sec": epoch_time_sec,
                "num_params": num_params,
                "train_samples": train_samples,
                "samples_per_sec": samples_per_sec,
                "cum_train_samples": self.cum_train_samples,
                "cum_time_sec": self.cum_time_sec,
            }
            for key in ("pixel_acc", "mean_acc", "miou"):
                if key in val_metrics:
                    entry[key] = val_metrics[key]
            if peak_mem_bytes is not None:
                entry["peak_mem_bytes"] = peak_mem_bytes
            self.history.append(entry)
            if metrics_path is not None:
                path = Path(metrics_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(self.history, indent=2))

            logging.info("epoch\t%s", self.epoch)
            logging.info("\ttrain loss\t%s", train_loss)
            logging.info("\tval loss\t%s", val_loss)
            for key in ("pixel_acc", "mean_acc", "miou"):
                if key in val_metrics:
                    logging.info("\tval %s\t%.4f", key, val_metrics[key])
            logging.info("\tepoch time (s)\t%s", epoch_time_sec)
            logging.info("\tsamples/sec\t%s", samples_per_sec)
            if peak_mem_bytes is not None:
                logging.info("\tpeak mem (bytes)\t%s", peak_mem_bytes)

            if epoch_end is not None:
                epoch_end(model)

            if (
                self.patience is not None
                and self.epochs_without_improvement >= self.patience
            ):
                logging.info(
                    "early stopping after epoch %s (no %s improvement for %s epochs)",
                    self.epoch,
                    self.monitor,
                    self.patience,
                )
                break

        return self.best_val_loss

    def compute_loss(
        self,
        model: torch.nn.Module,
        batch: Mapping[str, torch.Tensor],
        model_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """
        Move batch to device and delegate the training objective to the model.

        :param model: model with compute_loss
        :param batch: mapping of tensors for one minibatch
        :param model_kwargs: forwarded to model.compute_loss
        :return: scalar loss
        """
        batch = {
            k: v.to(self.device, non_blocking=True) for k, v in batch.items()
        }
        with self._autocast():
            return model.compute_loss(batch, model_kwargs or {})

    def train_epoch(
        self,
        model: torch.nn.Module,
        data: DataLoader,
        model_kwargs: dict[str, Any] | None = None,
    ) -> tuple[float, int]:
        """
        Run a single training epoch.

        :param model: model with compute_loss
        :param data: training dataloader
        :param model_kwargs: forwarded to model.compute_loss
        :return: mean batch loss and sample count
        """
        model.train()
        model_kwargs = model_kwargs or {}
        total_loss = torch.zeros((), device=self.device)
        n_batches = 0
        train_samples = 0

        for batch in (p_bar := tqdm(data, f"Train epoch {self.epoch} | last loss NaN")):
            train_samples += next(iter(batch.values())).shape[0]
            self.optimizer.zero_grad(set_to_none=True)

            loss = self.compute_loss(model, batch, model_kwargs)
            loss.backward()
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            total_loss += loss.detach()
            n_batches += 1
            if n_batches % 20 == 0:
                p_bar.set_description(
                    f"Train epoch {self.epoch} | last loss {loss.item():.4f}"
                )

        return (total_loss / max(n_batches, 1)).item(), train_samples

    @torch.no_grad()
    def validate(
        self,
        model: torch.nn.Module,
        data: DataLoader,
        model_kwargs: dict[str, Any] | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """
        Evaluate on data in one forward pass per batch.

        :param model: RedNet-style model: model(rgb, depth) -> logits [B, C, H, W]
        :param data: dataloader yielding rgb / depth / label
        :param model_kwargs: ignore_index and class_weight, as for compute_loss
        :return: mean cross-entropy loss and metrics (pixel_acc, mean_acc, miou,
            class_iou; empty if num_classes is not set)
        """
        model.eval()
        model_kwargs = model_kwargs or {}
        ignore_index = int(model_kwargs.get("ignore_index", 255))
        class_weight = model_kwargs.get("class_weight")
        confusion = (
            ConfusionMatrix(self.num_classes, ignore_index, self.device)
            if self.num_classes is not None
            else None
        )
        total_loss = torch.zeros((), device=self.device)
        n_batches = 0

        for batch in (p_bar := tqdm(data, "Validation | last loss NaN")):
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            label = batch["label"]
            with self._autocast():
                logits = model(batch["rgb"], batch["depth"])
            logits = logits.float()
            weight = None
            if class_weight is not None:
                weight = class_weight.to(device=logits.device, dtype=logits.dtype)
            loss = F.cross_entropy(
                logits, label, weight=weight, ignore_index=ignore_index
            )
            if confusion is not None:
                confusion.update(logits.argmax(1), label)
            total_loss += loss.detach()
            n_batches += 1
            if n_batches % 20 == 0:
                p_bar.set_description(f"Validation | last loss {loss.item():.4f}")

        metrics = confusion.compute() if confusion is not None else {}
        return (total_loss / max(n_batches, 1)).item(), metrics
