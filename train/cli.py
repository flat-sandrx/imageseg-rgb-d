"""CLI for training RedNet on SUN RGB-D."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core import (
    DEFAULT_IMAGE_SIZE,
    IGNORE_INDEX,
    RedNet,
    holdout_indices,
    make_sunrgbd_dataloader,
    make_sunrgbd_loaders,
    median_frequency_weights,
)
from train.trainer import Trainer

_DEFAULT_DATA = _ROOT / "dataset" / "SUN_RGBD-master"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train RedNet on SUN RGB-D with Trainer."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_DEFAULT_DATA,
        help="SUN RGB-D root (default: dataset/SUN_RGBD-master)",
    )
    parser.add_argument(
        "--backbone",
        choices=("resnet18", "resnet34", "resnet50"),
        default="resnet50",
        help="encoder backbone (default: resnet50)",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        choices=(13, 37),
        default=37,
        help="label set (default: 37)",
    )
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--lr-decay-rate",
        type=float,
        default=0.8,
        help="multiply lr by this every --lr-epoch-per-decay epochs",
    )
    parser.add_argument("--lr-epoch-per-decay", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--device",
        default="auto",
        help="cuda, cpu, or auto (default: auto)",
    )
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="load ImageNet encoder weights (default: true)",
    )
    parser.add_argument(
        "--class-weights",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="median-frequency CE weights from the train labels (default: true)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="early-stop after this many epochs without improvement of --monitor; 0 disables",
    )
    parser.add_argument(
        "--monitor",
        choices=("miou", "val_loss"),
        default="miou",
        help="metric for best checkpoint and early stopping (default: miou)",
    )
    parser.add_argument(
        "--val-from-train",
        type=int,
        default=500,
        help="hold out this many train images as val (the shipped val list is part of "
        "test, so it would leak); 0 uses the shipped val list (default: 500)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from <out-dir>/last.pt if it exists (fresh start otherwise)",
    )
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="do not evaluate best.pt on the test split after training",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-3,
        help="minimum improvement of --monitor (mIoU is in [0, 1])",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=None,
        help="clip gradient norm if set",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="bf16 autocast on CUDA",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="checkpoint and metrics directory (default: runs/rednet-<backbone>)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> float:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    out_dir = args.out_dir or (_ROOT / "runs" / f"rednet-{args.backbone}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    metrics_path = out_dir / "metrics.json"

    train_data, val_data = make_sunrgbd_loaders(
        root=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
        num_classes=args.num_classes,
        image_size=DEFAULT_IMAGE_SIZE,
        val_from_train=args.val_from_train,
    )
    model = RedNet(
        name=args.backbone,
        num_classes=args.num_classes,
        pretrained=args.pretrained,
    )
    class_weight = None
    if args.class_weights:
        logging.info("computing median-frequency class weights")
        train_idx = None
        if args.val_from_train > 0:
            train_idx, _ = holdout_indices(
                args.data_dir, args.num_classes, args.val_from_train
            )
        class_weight = median_frequency_weights(
            root=args.data_dir,
            num_classes=args.num_classes,
            image_size=DEFAULT_IMAGE_SIZE,
            indices=train_idx,
        )
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = max(len(train_data), 1)
    decay_steps = max(args.lr_epoch_per_decay, 1) * steps_per_epoch
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: args.lr_decay_rate ** (step // decay_steps),
    )
    patience = None if args.patience <= 0 else args.patience
    autocast_dtype = torch.bfloat16 if args.amp and device.type == "cuda" else None
    trainer = Trainer(
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        max_grad_norm=args.max_grad_norm,
        autocast_dtype=autocast_dtype,
        patience=patience,
        min_delta=args.min_delta,
        num_classes=args.num_classes,
        monitor=args.monitor,
    )

    def save_atomic(obj: dict, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save(obj, tmp)
        tmp.replace(path)  # a job killed mid-write never leaves a corrupt checkpoint

    def save_best(trained: torch.nn.Module) -> None:
        save_atomic(
            {
                "model": trained.state_dict(),
                "epoch": trainer.epoch,
                "best_val_loss": trainer.best_val_loss,
                "best_score": trainer.best_score,
                "monitor": args.monitor,
                "backbone": args.backbone,
                "num_classes": args.num_classes,
            },
            ckpt_path,
        )
        logging.info("saved %s", ckpt_path)

    def save_last(trained: torch.nn.Module) -> None:
        save_atomic(
            {
                "model": trained.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "trainer": trainer.state_dict(),
                "backbone": args.backbone,
                "num_classes": args.num_classes,
            },
            last_path,
        )

    if args.resume and last_path.is_file():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        if state["backbone"] != args.backbone or state["num_classes"] != args.num_classes:
            raise SystemExit(f"{last_path} was made for a different backbone/num-classes")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        trainer.load_state_dict(state["trainer"])
        logging.info("resumed from %s at epoch %s", last_path, trainer.epoch)

    logging.info(
        "training %s on %s (%s train / %s val batches)",
        args.backbone,
        device,
        len(train_data),
        len(val_data),
    )
    best = trainer(
        model,
        train_data,
        val_data,
        epochs=args.epochs,
        model_save=save_best,
        epoch_end=save_last,
        metrics_path=metrics_path,
        ignore_index=IGNORE_INDEX,
        class_weight=class_weight,
    )
    logging.info("best val loss %s, best %s %s", best, args.monitor, trainer.best_score)

    if not args.skip_test and ckpt_path.is_file():
        best_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_state["model"])
        test_data = make_sunrgbd_dataloader(
            root=args.data_dir,
            split="test",
            batch_size=args.batch_size,
            num_workers=args.workers,
            num_classes=args.num_classes,
            image_size=DEFAULT_IMAGE_SIZE,
            augment=False,
        )
        test_loss, test_metrics = trainer.validate(
            model, test_data, {"ignore_index": IGNORE_INDEX, "class_weight": class_weight}
        )
        test_metrics["loss"] = test_loss
        test_metrics["epoch"] = best_state["epoch"]
        (out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
        logging.info(
            "test: pixel_acc %.4f mean_acc %.4f mIoU %.4f",
            test_metrics["pixel_acc"],
            test_metrics["mean_acc"],
            test_metrics["miou"],
        )
    return best


if __name__ == "__main__":
    main()
