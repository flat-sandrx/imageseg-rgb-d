"""SUN RGB-D loaders for RGB-D semantic segmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ColorJitter

Split = Literal["train", "val", "test"]

DEFAULT_IMAGE_SIZE = (480, 640)  # H, W
IGNORE_INDEX = 255
# ImageNet RGB stats.
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)
# SUN RGB-D uint16 depth maps.
DEPTH_MEAN = (19050.0,)
DEPTH_STD = (9650.0,)

_DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "dataset" / "SUN_RGBD-master"

_SPLIT_FILES: dict[tuple[int, Split], str] = {
    (37, "train"): "train37.txt",
    (37, "val"): "split/val37.txt",
    (37, "test"): "test37.txt",
    (13, "train"): "train13.txt",
    (13, "val"): "split/val13.txt",
    (13, "test"): "test13.txt",
}


class RGBDAugment(nn.Module):
    """Apply one spatial transform to RGB, depth, and labels.

    rgb:   float [3, H, W] in [0, 1]
    depth: float [1, H, W]
    label: long  [H, W]
    """

    def __init__(
        self,
        image_size: Sequence[int],
        scale_range: tuple[float, float] = (1.0, 1.4),
        ignore_index: int = IGNORE_INDEX,
        brightness: float = 0.1,
        saturation: float = 0.1,
        hue: float = 0.05,
        flip_p: float = 0.5,
    ) -> None:
        super().__init__()
        if len(image_size) != 2:
            raise ValueError(f"image_size must be (H, W), got {tuple(image_size)}")
        if not 0.0 <= flip_p <= 1.0:
            raise ValueError(f"flip_p must be in [0, 1], got {flip_p}")
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.scale_range = (float(min(scale_range)), float(max(scale_range)))
        if self.scale_range[0] <= 0:
            raise ValueError(f"scale_range must be positive, got {scale_range}")
        self.ignore_index = ignore_index
        self.flip_p = flip_p
        self.jitter = ColorJitter(brightness=brightness, saturation=saturation, hue=hue)

    def forward(
        self, rgb: Tensor, depth: Tensor, label: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        if not self.training:
            return rgb, depth, label

        height, width = self.image_size
        scale = float(torch.empty(1).uniform_(*self.scale_range))
        scaled = (
            max(1, int(round(scale * rgb.shape[-2]))),
            max(1, int(round(scale * rgb.shape[-1]))),
        )
        rgb = F.interpolate(
            rgb.unsqueeze(0), size=scaled, mode="bilinear", align_corners=False
        ).squeeze(0)
        depth = F.interpolate(depth.unsqueeze(0), size=scaled, mode="nearest").squeeze(0)
        label = (
            F.interpolate(label[None, None].float(), size=scaled, mode="nearest")
            .squeeze(0)
            .squeeze(0)
            .long()
        )
        rgb = self.jitter(rgb)

        pad_h = max(0, height - rgb.shape[-2])
        pad_w = max(0, width - rgb.shape[-1])
        if pad_h or pad_w:
            rgb = F.pad(rgb, (0, pad_w, 0, pad_h), mode="reflect")
            depth = F.pad(depth, (0, pad_w, 0, pad_h), mode="replicate")
            label = F.pad(label, (0, pad_w, 0, pad_h), value=self.ignore_index)

        top = int(torch.randint(0, rgb.shape[-2] - height + 1, (1,)))
        left = int(torch.randint(0, rgb.shape[-1] - width + 1, (1,)))
        rgb = rgb[:, top : top + height, left : left + width]
        depth = depth[:, top : top + height, left : left + width]
        label = label[top : top + height, left : left + width]

        if torch.rand(()) < self.flip_p:
            rgb = rgb.flip(-1)
            depth = depth.flip(-1)
            label = label.flip(-1)
        return rgb, depth, label


class SUNRGBDDataset(Dataset[dict[str, Tensor]]):
    """SUN RGB-D samples as training batches.

    Each item is a dict of tensors:
      rgb:   float32 [3, H, W], ImageNet-normalized
      depth: float32 [1, H, W], uint16 map standardized with DEPTH_MEAN / DEPTH_STD
      label: int64   [H, W], class ids in [0, num_classes); void is IGNORE_INDEX
    """

    def __init__(
        self,
        root: str | Path = _DEFAULT_ROOT,
        split: Split = "train",
        num_classes: int = 37,
        image_size: Sequence[int] = DEFAULT_IMAGE_SIZE,
        augment: bool | None = None,
        split_file: str | Path | None = None,
        scale_range: tuple[float, float] = (1.0, 1.4),
        transform: nn.Module | None = None,
        indices: Sequence[int] | None = None,
    ) -> None:
        if num_classes not in (13, 37):
            raise ValueError(f"num_classes must be 13 or 37, got {num_classes}")
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train, val, or test, got {split!r}")
        if len(image_size) != 2:
            raise ValueError(f"image_size must be (H, W), got {tuple(image_size)}")

        height, width = int(image_size[0]), int(image_size[1])
        if height < 32 or width < 32 or height % 32 or width % 32:
            raise ValueError(
                f"image_size {(height, width)} must be >= 32 and divisible by 32"
            )

        self.root = Path(root)
        self.split = split
        self.num_classes = num_classes
        self.image_size = (height, width)
        self.augment = split == "train" if augment is None else bool(augment)
        if transform is not None:
            self.transform = transform
        elif self.augment:
            self.transform = RGBDAugment(
                self.image_size, scale_range, ignore_index=IGNORE_INDEX
            )
        else:
            self.transform = None

        if split_file is None:
            split_path = self.root / _SPLIT_FILES[(num_classes, split)]
        else:
            split_path = Path(split_file)
            if not split_path.is_absolute():
                split_path = self.root / split_path
        self.split_file = split_path
        if not self.split_file.is_file():
            raise FileNotFoundError(f"split file not found: {self.split_file}")

        samples: list[tuple[Path, Path, Path]] = []
        for line_no, raw in enumerate(
            self.split_file.read_text(encoding="utf-8").splitlines(), 1
        ):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(
                    f"{self.split_file}:{line_no}: expected 'rgb depth label', got {line!r}"
                )
            rgb_rel, depth_rel, label_rel = parts
            samples.append(
                (self.root / rgb_rel, self.root / depth_rel, self.root / label_rel)
            )
        if not samples:
            raise RuntimeError(f"no samples listed in {self.split_file}")
        if indices is not None:
            samples = [samples[i] for i in indices]
            if not samples:
                raise RuntimeError("indices selected no samples")
        self.samples = samples

        missing = [path for path in self.samples[0] if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"dataset file not found: {missing[0]}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        rgb_path, depth_path, label_path = self.samples[index]
        with Image.open(rgb_path) as image:
            rgb = image.convert("RGB")
        with Image.open(depth_path) as image:
            depth = image.copy()
        with Image.open(label_path) as image:
            label = image.copy()

        if rgb.size != depth.size or rgb.size != label.size:
            raise ValueError(
                f"spatial mismatch for {rgb_path.name}: "
                f"rgb {rgb.size}, depth {depth.size}, label {label.size}"
            )

        height, width = self.image_size
        rgb = rgb.resize((width, height), Image.BILINEAR)
        depth = depth.resize((width, height), Image.NEAREST)
        label = label.resize((width, height), Image.NEAREST)

        rgb_np = np.asarray(rgb, dtype=np.uint8)
        depth_np = np.asarray(depth, dtype=np.uint16)
        label_np = np.asarray(label, dtype=np.int32)

        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_np.transpose(2, 0, 1))).float()
        rgb_t = rgb_t / 255.0
        depth_t = torch.from_numpy(
            np.ascontiguousarray(depth_np[None, ...].astype(np.float32))
        )
        mapped = label_np.astype(np.int64) - 1
        mapped[(label_np <= 0) | (label_np > self.num_classes)] = IGNORE_INDEX
        label_t = torch.from_numpy(np.ascontiguousarray(mapped))

        if self.transform is not None:
            rgb_t, depth_t, label_t = self.transform(rgb_t, depth_t, label_t)

        rgb_t = (rgb_t - rgb_t.new_tensor(RGB_MEAN)[:, None, None]) / rgb_t.new_tensor(
            RGB_STD
        )[:, None, None]
        depth_t = (
            depth_t - depth_t.new_tensor(DEPTH_MEAN)[:, None, None]
        ) / depth_t.new_tensor(DEPTH_STD)[:, None, None]
        return {"rgb": rgb_t, "depth": depth_t, "label": label_t}


def median_frequency_weights(
    root: str | Path = _DEFAULT_ROOT,
    num_classes: int = 37,
    split: Split = "train",
    split_file: str | Path | None = None,
    image_size: Sequence[int] = DEFAULT_IMAGE_SIZE,
    indices: Sequence[int] | None = None,
) -> Tensor:
    """Median-frequency class weights from SUN RGB-D labels (optionally a subset).

    freq[c] is pixels of class c divided by pixels in images that contain c.
    weight[c] = median(freq) / freq[c]. Absent classes get weight 0.
    """
    dataset = SUNRGBDDataset(
        root=root,
        split=split,
        num_classes=num_classes,
        image_size=image_size,
        split_file=split_file,
        augment=False,
        indices=indices,
    )
    height, width = dataset.image_size
    counts = np.zeros(num_classes, dtype=np.int64)
    image_pixels = np.zeros(num_classes, dtype=np.int64)
    for _, _, label_path in dataset.samples:
        with Image.open(label_path) as image:
            label = image.resize((width, height), Image.NEAREST)
        label_np = np.asarray(label, dtype=np.int32)
        valid = (label_np > 0) & (label_np <= num_classes)
        class_counts = np.bincount(
            label_np[valid].astype(np.int64) - 1, minlength=num_classes
        )
        counts += class_counts
        image_pixels[class_counts > 0] += label_np.size

    present = image_pixels > 0
    if not np.any(present):
        raise RuntimeError(f"no labeled pixels in {dataset.split_file}")
    freq = np.zeros(num_classes, dtype=np.float64)
    freq[present] = counts[present] / image_pixels[present]
    weights = np.zeros(num_classes, dtype=np.float32)
    weights[present] = (np.median(freq[present]) / freq[present]).astype(np.float32)
    return torch.from_numpy(weights)


def make_sunrgbd_dataloader(
    root: str | Path = _DEFAULT_ROOT,
    split: Split = "train",
    batch_size: int = 5,
    num_workers: int = 4,
    num_classes: int = 37,
    image_size: Sequence[int] = DEFAULT_IMAGE_SIZE,
    augment: bool | None = None,
    shuffle: bool | None = None,
    pin_memory: bool | None = None,
    drop_last: bool | None = None,
    **dataset_kwargs,
) -> DataLoader:
    """Build one SUN RGB-D DataLoader that yields Trainer-compatible batches."""
    dataset = SUNRGBDDataset(
        root=root,
        split=split,
        num_classes=num_classes,
        image_size=image_size,
        augment=augment,
        **dataset_kwargs,
    )
    is_train = dataset.augment
    if shuffle is None:
        shuffle = is_train
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    if drop_last is None:
        drop_last = False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
    )


def holdout_indices(
    root: str | Path = _DEFAULT_ROOT,
    num_classes: int = 37,
    val_size: int = 500,
    seed: int = 0,
) -> tuple[list[int], list[int]]:
    """Deterministic (train_indices, val_indices) split of the train list.

    The shipped val list is a subset of the test list, so selecting checkpoints on it
    would leak into test; holding out part of train keeps test untouched.
    """
    n = len(SUNRGBDDataset(root=root, split="train", num_classes=num_classes, augment=False))
    if not 0 < val_size < n:
        raise ValueError(f"val_size must be in (0, {n}), got {val_size}")
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return sorted(perm[val_size:]), sorted(perm[:val_size])


def make_sunrgbd_loaders(
    root: str | Path = _DEFAULT_ROOT,
    batch_size: int = 5,
    num_workers: int = 4,
    num_classes: int = 37,
    image_size: Sequence[int] = DEFAULT_IMAGE_SIZE,
    val_split: Split = "val",
    val_from_train: int = 0,
    split_seed: int = 0,
    **dataset_kwargs,
) -> tuple[DataLoader, DataLoader]:
    """Train and val loaders for Trainer(train_data, val_data).

    If val_from_train > 0, val is that many images held out of train (see
    holdout_indices) instead of the shipped val list.
    """
    train_kwargs: dict = {}
    val_kwargs: dict = {}
    if val_from_train > 0:
        train_idx, val_idx = holdout_indices(
            root, num_classes, val_from_train, split_seed
        )
        train_kwargs["indices"] = train_idx
        val_kwargs["indices"] = val_idx
        val_split = "train"
    train_loader = make_sunrgbd_dataloader(
        root=root,
        split="train",
        batch_size=batch_size,
        num_workers=num_workers,
        num_classes=num_classes,
        image_size=image_size,
        augment=True,
        **train_kwargs,
        **dataset_kwargs,
    )
    val_loader = make_sunrgbd_dataloader(
        root=root,
        split=val_split,
        batch_size=batch_size,
        num_workers=num_workers,
        num_classes=num_classes,
        image_size=image_size,
        augment=False,
        shuffle=False,
        drop_last=False,
        **val_kwargs,
        **dataset_kwargs,
    )
    return train_loader, val_loader
