"""Train Mask2Former with native set-prediction loss using DDP (five-fold CV).

Transformers target convention:
- semantic class 0 = background
- semantic class 1 = corrosion
- the final query class is no-object and is handled internally by Mask2Former

This script intentionally writes checkpoints to runs/mask2former_native so
legacy CrossEntropy/three-channel checkpoints are not overwritten.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import Mask2FormerForUniversalSegmentation


def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if (candidate / "shared_utils").is_dir() and (candidate / "configs").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing shared_utils/ and configs.")


BASE_DIR = find_project_root()
sys.path.insert(0, str(BASE_DIR))

from configs import (  # noqa: E402
    BATCH_SIZE,
    CV_SPLITS_PATH,
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    METADATA_PATH,
    MODEL_CONFIGS,
    NUM_WORKERS,
    PATIENCE,
    SAVE_DIR,
    WEIGHT_DECAY,
)
from shared_utils.augmentation import get_train_transform, get_val_transform  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402
from mask2former_native_utils import (  # noqa: E402
    TRAINING_OBJECTIVE,
    calculate_binary_segmentation_metrics,
    enable_torch_ddp_loss_normalization,
    mask2former_semantic_scores,
    prepare_binary_masks,
    prepare_mask2former_targets,
)


OUTPUT_DIR = Path(SAVE_DIR) / "mask2former_native"


def set_seed(seed: int, rank: int) -> None:
    process_seed = int(seed) + int(rank)
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    torch.cuda.manual_seed_all(process_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    try:
        import cv2
        cv2.setNumThreads(0)
    except ImportError:
        pass


def setup_ddp(rank: int, world_size: int, backend: str) -> None:
    # Match the working Windows/Gloo setup used in the other project trainers.
    dist.init_process_group(backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_ddp() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def reduce_weighted(local_sum: float, local_count: int, device: torch.device, backend: str) -> float:
    reduction_device = device if backend == "nccl" else torch.device("cpu")
    values = torch.tensor(
        [float(local_sum), float(local_count)], dtype=torch.float64, device=reduction_device
    )
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return float((values[0] / values[1].clamp(min=1.0)).item())


def synchronize_model_buffers(module: torch.nn.Module, backend: str) -> None:
    """Synchronize buffers before distributed validation shards are evaluated."""
    for buffer in module.buffers():
        if backend == "nccl":
            dist.broadcast(buffer, src=0)
        else:
            value = buffer.detach().cpu()
            dist.broadcast(value, src=0)
            buffer.copy_(value.to(device=buffer.device, dtype=buffer.dtype))


def ordered_metadata_rows(metadata: pd.DataFrame, image_ids: list[str], label: str) -> pd.DataFrame:
    ids = [str(value).strip() for value in image_ids]
    indexed = metadata.copy()
    indexed["specimen_id"] = indexed["specimen_id"].astype(str).str.strip()
    if indexed["specimen_id"].duplicated().any():
        raise ValueError("metadata.csv contains duplicate specimen_id values.")
    indexed = indexed.set_index("specimen_id", drop=False)
    missing = [value for value in ids if value not in indexed.index]
    if missing:
        raise ValueError(f"{label}: {len(missing)} image IDs missing from metadata: {missing[:5]}")
    return indexed.loc[ids].reset_index(drop=True)


def load_cv_data() -> tuple[list[dict[str, Any]], pd.DataFrame]:
    with open(CV_SPLITS_PATH, "r", encoding="utf-8") as handle:
        splits = json.load(handle)
    if not isinstance(splits, list) or len(splits) != 5:
        raise ValueError(f"Expected five CV splits in {CV_SPLITS_PATH}, found {len(splits)}.")
    metadata = pd.read_csv(METADATA_PATH)
    required = {"specimen_id", "image_path", "mask_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv missing columns: {sorted(missing)}")
    metadata["specimen_id"] = metadata["specimen_id"].astype(str).str.strip()
    if metadata["specimen_id"].duplicated().any():
        raise ValueError("metadata.csv contains duplicate specimen_id values.")
    return splits, metadata


def build_model(model_name: str, local_files_only: bool, device: torch.device) -> Mask2FormerForUniversalSegmentation:
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        model_name,
        num_labels=2,
        ignore_mismatched_sizes=True,
        local_files_only=local_files_only,
    )
    if model.config.num_labels != 2:
        raise RuntimeError(f"Expected model.config.num_labels=2, got {model.config.num_labels}.")
    return model.to(device)


def train_one_fold(
    rank: int,
    world_size: int,
    fold_data: dict[str, Any],
    metadata: pd.DataFrame,
    base_seed: int,
    backend: str,
) -> dict[str, Any]:
    fold_number = int(fold_data.get("fold", 0)) + 1
    fold_seed = int(base_seed) + (fold_number - 1) * world_size
    set_seed(fold_seed, rank)
    device = torch.device(f"cuda:{rank}")
    is_main = rank == 0

    train_meta = ordered_metadata_rows(metadata, fold_data["train"]["specimens"], f"fold {fold_number} train")
    val_meta = ordered_metadata_rows(metadata, fold_data["val"]["specimens"], f"fold {fold_number} validation")
    train_dataset = CorrosionDataset(
        train_meta["image_path"].tolist(), train_meta["mask_path"].tolist(),
        transform=get_train_transform(),
    )
    val_dataset = CorrosionDataset(
        val_meta["image_path"].tolist(), val_meta["mask_path"].tolist(),
        transform=get_val_transform(),
    )

    mc = MODEL_CONFIGS["mask2former"]
    model_name = mc.get("model_name", "facebook/mask2former-swin-tiny-coco-panoptic")
    local_files_only = bool(mc.get("local_files_only", True))
    learning_rate = float(mc.get("learning_rate", LEARNING_RATE))
    weight_decay = float(mc.get("weight_decay", WEIGHT_DECAY))
    batch_size = int(mc.get("batch_size", BATCH_SIZE))
    if batch_size < 1:
        raise ValueError(f"Invalid per-GPU batch size: {batch_size}")

    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank,
        shuffle=True, seed=fold_seed, drop_last=False,
    )
    train_generator = torch.Generator().manual_seed(fold_seed + rank)
    val_sampler = DistributedSampler(
        val_dataset, num_replicas=world_size, rank=rank,
        shuffle=False, seed=fold_seed, drop_last=False,
    )
    val_generator = torch.Generator().manual_seed(fold_seed + 10_000 + rank)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=train_sampler,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
        worker_init_fn=worker_init_fn, generator=train_generator,
    )
    # The native criterion performs an all-reduce of the target-mask count.
    # DistributedSampler gives every rank the same number of validation
    # samples/batches (padding at most world_size-1 samples when necessary),
    # so all ranks execute the same number of criterion collectives.
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, sampler=val_sampler,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=False,
        worker_init_fn=worker_init_fn, generator=val_generator,
    )

    if is_main:
        print(f"\n{'=' * 68}\nMask2Former native set-prediction | CV fold {fold_number}\n{'=' * 68}")
        print(f"Train/validation images: {len(train_dataset)}/{len(val_dataset)}")
        print(
            f"Train drop_last=True | validation sampler padding: "
            f"{val_sampler.total_size - len(val_dataset)} image(s)"
        )
        print(f"Per-GPU batch: {batch_size} | nominal global batch: {batch_size * world_size}")
        print(f"Model: {model_name} | local_files_only={local_files_only}")
        print(f"Objective: {TRAINING_OBJECTIVE} | backend={backend}", flush=True)

    model = build_model(model_name, local_files_only, device)
    enable_torch_ddp_loss_normalization(model, world_size)
    model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True) if is_main else None
    dist.barrier()
    checkpoint_path = OUTPUT_DIR / f"fold{fold_number}_best.pth"
    history_path = OUTPUT_DIR / f"fold{fold_number}_training_history.csv"
    best_val_loss = float("inf")
    best_val_dice = float("nan")
    best_epoch = 0
    patience_counter = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, EPOCHS + 1):
        train_sampler.set_epoch(epoch - 1)
        model.train()
        local_train_sum = 0.0
        local_train_count = 0

        for images, masks in tqdm(
            train_loader, desc=f"CV fold {fold_number} | epoch {epoch}/{EPOCHS}",
            disable=not is_main, leave=False,
        ):
            images = images.to(device, non_blocking=True)
            masks = prepare_binary_masks(masks.to(device, non_blocking=True))
            mask_labels, class_labels = prepare_mask2former_targets(masks)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(pixel_values=images, mask_labels=mask_labels, class_labels=class_labels)
            loss = outputs.loss
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite/None native Mask2Former loss in CV fold {fold_number}, epoch {epoch}.")
            loss.backward()
            optimizer.step()

            batch_n = int(images.shape[0])
            local_train_sum += float(loss.detach().item()) * batch_n
            local_train_count += batch_n

        avg_train_loss = reduce_weighted(local_train_sum, local_train_count, device, backend)

        model.eval()
        synchronize_model_buffers(model.module, backend)
        local_val_loss_sum = 0.0
        local_val_count = 0
        local_val_dice_sum = 0.0
        local_val_dice_count = 0
        # Native Mask2Former samples points stochastically for matching/loss.
        # Use a fixed validation RNG seed on each rank and restore its training
        # RNG state afterwards, so checkpoint selection does not perturb training.
        validation_seed = int(fold_seed) + 1_000_000
        with torch.random.fork_rng(devices=[rank], enabled=True):
            torch.manual_seed(validation_seed)
            torch.cuda.manual_seed(validation_seed)
            with torch.no_grad():
                for images, masks in val_loader:
                    images = images.to(device, non_blocking=True)
                    masks = prepare_binary_masks(masks.to(device, non_blocking=True))
                    mask_labels, class_labels = prepare_mask2former_targets(masks)
                    outputs = model.module(pixel_values=images, mask_labels=mask_labels, class_labels=class_labels)
                    val_loss = outputs.loss
                    if val_loss is None or not torch.isfinite(val_loss):
                        raise RuntimeError(f"Non-finite/None validation loss in CV fold {fold_number}, epoch {epoch}.")
                    batch_n = int(images.shape[0])
                    local_val_loss_sum += float(val_loss.item()) * batch_n
                    local_val_count += batch_n

                    scores = mask2former_semantic_scores(outputs, target_size=tuple(masks.shape[-2:]))
                    predictions = scores.argmax(dim=1)
                    for prediction, target in zip(predictions, masks):
                        if int(target.sum().item()) > 0:
                            values = calculate_binary_segmentation_metrics(prediction, target)
                            local_val_dice_sum += values["dice"]
                            local_val_dice_count += 1

        avg_val_loss = reduce_weighted(local_val_loss_sum, local_val_count, device, backend)
        avg_val_dice = reduce_weighted(local_val_dice_sum, local_val_dice_count, device, backend)
        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])

        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            best_val_dice = avg_val_dice
            best_epoch = epoch
            patience_counter = 0
            if is_main:
                torch.save({
                    "model": model.module.state_dict(),
                    "training_objective": TRAINING_OBJECTIVE,
                    "num_semantic_classes": 2,
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "best_val_dice": best_val_dice,
                    "model_name": model_name,
                    "fold": fold_number,
                    "seed": fold_seed,
                    "world_size": world_size,
                    "per_gpu_batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "loss_description": "Hugging Face Mask2Former native set-prediction loss (class, mask, Dice)",
                }, checkpoint_path)
        else:
            patience_counter += 1

        if is_main:
            print(
                f"Fold {fold_number} | Epoch {epoch:03d}/{EPOCHS} | "
                f"Train loss={avg_train_loss:.6f} | Val loss={avg_val_loss:.6f} | "
                f"Val Dice={avg_val_dice * 100.0:.2f}% | LR={current_lr:.3e}"
            )
            history.append({
                "epoch": epoch, "train_loss": avg_train_loss,
                "val_loss": avg_val_loss, "val_dice_corrosion_only": avg_val_dice,
                "learning_rate": current_lr, "is_best": int(is_best),
            })
            pd.DataFrame(history).to_csv(history_path, index=False)

        if patience_counter >= PATIENCE:
            if is_main:
                print(f"Early stopping CV fold {fold_number} at epoch {epoch}; best epoch={best_epoch}.")
            break

    dist.barrier()
    result = {
        "fold": fold_number,
        "n_train_images": len(train_dataset),
        "n_val_images": len(val_dataset),
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "best_val_loss": float(best_val_loss),
        "best_val_dice_corrosion_only": float(best_val_dice),
        "seed": int(fold_seed),
        "training_objective": TRAINING_OBJECTIVE,
    }
    if is_main:
        print(f"Finished CV fold {fold_number}. Checkpoint: {checkpoint_path}")
    del model, optimizer, scheduler, train_loader, val_loader, train_sampler, val_sampler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def ddp_worker(rank: int, world_size: int, folds_to_run: list[int], seed: int, backend: str) -> None:
    setup_ddp(rank, world_size, backend)
    try:
        splits, metadata = load_cv_data()
        results = []
        for fold_number in folds_to_run:
            fold_data = splits[fold_number - 1]
            result = train_one_fold(rank, world_size, fold_data, metadata, seed, backend)
            if rank == 0:
                results.append(result)
        if rank == 0:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            summary_path = OUTPUT_DIR / "training_summary.json"
            # Preserve earlier pilot/staged fold runs; replace only folds in this
            # invocation so fold 1 is not lost when folds 2-5 are run later.
            previous: dict[int, dict[str, Any]] = {}
            if summary_path.is_file():
                try:
                    with summary_path.open("r", encoding="utf-8") as handle:
                        previous_rows = json.load(handle)
                    if isinstance(previous_rows, list):
                        previous = {int(row["fold"]): row for row in previous_rows if "fold" in row}
                except (json.JSONDecodeError, OSError, TypeError, KeyError, ValueError):
                    previous = {}
            previous.update({int(row["fold"]): row for row in results})
            merged_results = [previous[number] for number in range(1, 6) if number in previous]
            with summary_path.open("w", encoding="utf-8") as handle:
                json.dump(merged_results, handle, indent=2, ensure_ascii=False)
            print(f"Training summary saved: {summary_path}")
    finally:
        cleanup_ddp()


def parse_args() -> argparse.Namespace:
    default_backend = "gloo" if os.name == "nt" else "nccl"
    parser = argparse.ArgumentParser(description="Train native Mask2Former using five-fold CV.")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[1, 2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default=default_backend)
    parser.add_argument("--master-port", type=int, default=12355)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if EPOCHS < 1:
        raise ValueError(f"EPOCHS must be >= 1, got {EPOCHS}.")
    if PATIENCE < 1:
        raise ValueError(f"PATIENCE must be >= 1, got {PATIENCE}.")
    if NUM_WORKERS < 0:
        raise ValueError(f"NUM_WORKERS must be >= 0, got {NUM_WORKERS}.")
    if "mask2former" not in MODEL_CONFIGS:
        raise KeyError("configs.MODEL_CONFIGS has no 'mask2former' entry.")
    model_cfg = MODEL_CONFIGS["mask2former"]
    configured_batch_size = int(model_cfg.get("batch_size", BATCH_SIZE))
    configured_lr = float(model_cfg.get("learning_rate", LEARNING_RATE))
    configured_weight_decay = float(model_cfg.get("weight_decay", WEIGHT_DECAY))
    if configured_batch_size < 1:
        raise ValueError(f"Mask2Former batch size must be >= 1, got {configured_batch_size}.")
    if configured_lr <= 0:
        raise ValueError(f"Mask2Former learning rate must be > 0, got {configured_lr}.")
    if configured_weight_decay < 0:
        raise ValueError(
            f"Mask2Former weight decay must be >= 0, got {configured_weight_decay}."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; this script requires CUDA GPUs.")
    if args.world_size < 2 or torch.cuda.device_count() < args.world_size:
        raise RuntimeError(
            f"Requested world_size={args.world_size}; visible CUDA devices={torch.cuda.device_count()}."
        )
    if args.backend == "nccl" and os.name == "nt":
        raise RuntimeError("NCCL is unavailable in native Windows PyTorch; use Gloo.")
    if not 1 <= args.master_port <= 65535:
        raise ValueError("--master-port must be between 1 and 65535.")
    if len(args.folds) != len(set(args.folds)):
        raise ValueError("Duplicate fold numbers were supplied.")

    splits, metadata = load_cv_data()
    for fold_number in args.folds:
        fold = splits[fold_number - 1]
        for part in ("train", "val", "test"):
            if not fold.get(part, {}).get("specimens"):
                raise ValueError(f"CV fold {fold_number} has an empty {part} specimen list.")
    print(f"CV preflight passed: {len(metadata)} metadata rows; requested folds={args.folds}.")

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args.master_port)
    print(
        f"Starting native Mask2Former CV DDP | world_size={args.world_size} | "
        f"backend={args.backend} | port={args.master_port} | folds={args.folds}"
    )
    mp.spawn(
        ddp_worker,
        args=(args.world_size, args.folds, args.seed, args.backend),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()
