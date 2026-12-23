"""Segmentation metrics from a confusion matrix (rows = ground truth, cols = prediction)."""

from __future__ import annotations

import torch
from torch import Tensor


class ConfusionMatrix:
    """Accumulates a num_classes x num_classes confusion matrix, skipping ignored pixels."""

    def __init__(self, num_classes: int, ignore_index: int = 255, device="cpu") -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix = torch.zeros(
            num_classes, num_classes, dtype=torch.long, device=device
        )

    @torch.no_grad()
    def update(self, pred: Tensor, target: Tensor) -> None:
        """pred, target: integer class maps of identical shape."""
        pred, target = pred.flatten(), target.flatten()
        valid = (target != self.ignore_index) & (target >= 0) & (target < self.num_classes)
        idx = target[valid].long() * self.num_classes + pred[valid].long()
        counts = torch.bincount(idx, minlength=self.num_classes**2)
        self.matrix += counts.reshape(self.num_classes, self.num_classes).to(
            self.matrix.device
        )

    def compute(self) -> dict[str, float | list[float]]:
        """Pixel accuracy, mean class accuracy, mean IoU (classes absent from GT and
        predictions are excluded from the means), and per-class IoU (NaN if absent)."""
        m = self.matrix.double()
        tp = m.diag()
        gt = m.sum(1)
        pr = m.sum(0)
        union = gt + pr - tp
        present_gt = gt > 0
        present_union = union > 0
        iou = torch.where(present_union, tp / union.clamp(min=1), torch.full_like(tp, float("nan")))
        acc = tp[present_gt] / gt[present_gt]
        return {
            "pixel_acc": (tp.sum() / m.sum().clamp(min=1)).item(),
            "mean_acc": acc.mean().item() if acc.numel() else 0.0,
            "miou": iou[present_union].mean().item() if present_union.any() else 0.0,
            "class_iou": [None if torch.isnan(v) else v.item() for v in iou],
        }
