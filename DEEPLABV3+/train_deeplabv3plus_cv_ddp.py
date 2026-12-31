"""DeepLabV3+ (MobileNetV2) five-fold CV training with DDP.

Validation changes relative to the legacy trainer:
- validation is sharded without DistributedSampler padding/duplicate samples;
- rank-0 model buffers (including BatchNorm running statistics) are broadcast
  before validation because validation runs on model.module;
- validation CE is aggregated by the number of images, not the number of batches;
- checkpoint and summary writes are atomic;
- metadata rows retain the order declared in the split JSON;
- selected folds can be run independently without deleting completed folds;
- effective batch/LR/WD are checked against SegFormer and Mask2Former configs.

The model, loss, optimizer, scheduler, augmentation pipeline, and split JSON
schema remain consistent with the original project implementation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm


def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        has_config = (candidate / "configs.py").is_file() or (candidate / "configs").is_dir()
        if (candidate / "shared_utils").is_dir() and has_config:
            return candidate
    return here


BASE_DIR = find_project_root()
sys.path.insert(0, str(BASE_DIR))

from configs import (  # noqa: E402
    BATCH_SIZE,
    EPOCHS,
    NUM_WORKERS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    PATIENCE,
    METADATA_PATH,
    CV_SPLITS_PATH,
    SAVE_DIR,
    MODEL_CONFIGS,
)
from shared_utils.augmentation import get_train_transform, get_val_transform  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402


EXPECTED_FOLDS = 5
EXPECTED_IMAGES = 526
EXPECTED_CV_IMAGE_COUNTS = [
    (362, 50, 114),
    (364, 55, 107),
    (364, 67, 95),
    (345, 67, 114),
    (363, 67, 96),
]
BACKGROUND_SUFFIX_TO_LEVEL = {
    "A": "0.03",
    "B": "0.1",
    "C": "0.3",
    "D": "1",
    "E": "3",
}


def output_root() -> Path:
    configured = Path(SAVE_DIR)
    if not configured.is_absolute():
        configured = BASE_DIR / configured
    return configured / "deeplabv3plus_cv_checked_final"


def validate_hyperparameters(world_size: int) -> dict[str, Any]:
    """Require matched batch/LR/WD across the three CV model configurations.

    This check is deliberately explicit: all effective values are printed before
    training, and a mismatch stops the run rather than silently changing the
    controlled benchmark protocol.
    """
    model_names = ("segformer", "unetpp", "deeplabv3plus", "mask2former")
    effective: dict[str, dict[str, Any]] = {}
    for model_name in model_names:
        if model_name not in MODEL_CONFIGS:
            raise KeyError(f"MODEL_CONFIGS is missing required model key: {model_name}")
        config = MODEL_CONFIGS[model_name]
        effective[model_name] = {
            "batch_size": int(config.get("batch_size", BATCH_SIZE)),
            "learning_rate": float(config.get("learning_rate", LEARNING_RATE)),
            "weight_decay": float(config.get("weight_decay", WEIGHT_DECAY)),
        }

    reference = effective["segformer"]
    mismatches = []
    for model_name in model_names[1:]:
        for key, expected in reference.items():
            actual = effective[model_name][key]
            if actual != expected:
                mismatches.append(
                    f"{key}: SegFormer={expected}, {model_name}={actual}"
                )

    for model_name, values in effective.items():
        if values["batch_size"] < 1:
            raise ValueError(f"{model_name}: per-GPU batch_size must be >= 1")
        if values["learning_rate"] <= 0 or values["weight_decay"] < 0:
            raise ValueError(f"{model_name}: invalid learning_rate/weight_decay")
        print(
            f"{model_name}: per-GPU batch={values['batch_size']}, "
            f"global batch={values['batch_size'] * int(world_size)}, "
            f"LR={values['learning_rate']:.8g}, WD={values['weight_decay']:.8g}"
        )

    if mismatches:
        raise ValueError(
            "CV hyperparameters are not matched across SegFormer, UNet++, DeepLabV3+, "
            "and Mask2Former. Resolve this before the controlled benchmark: "
            + "; ".join(mismatches)
        )
    if int(EPOCHS) < 1 or int(PATIENCE) < 1 or int(NUM_WORKERS) < 0:
        raise ValueError("EPOCHS/PATIENCE must be >= 1 and NUM_WORKERS must be >= 0")

    print(
        f"Shared CV settings: epochs={int(EPOCHS)}, patience={int(PATIENCE)}, "
        f"workers={int(NUM_WORKERS)}, optimizer=AdamW, "
        f"scheduler=CosineAnnealingLR, loss=CrossEntropyLoss for SegFormer/UNet++/DeepLabV3+; Mask2Former uses its native composite loss"
    )
    return effective["deeplabv3plus"]


def atomic_torch_save(payload: dict[str, Any], destination: Path) -> None:
    """Write a checkpoint to a temporary sibling and atomically replace it."""
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json_save(payload: Any, destination: Path) -> None:
    """Atomically persist a JSON summary so interrupted writes cannot truncate it."""
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def set_seed(seed: int, rank: int) -> None:
    """Use one common sampler seed and distinct process RNG streams."""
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
    # Preserve the known-working native-Windows Gloo initialization order.
    dist.init_process_group(backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_ddp() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def get_base_id(specimen_id: str) -> str:
    parts = str(specimen_id).strip().split("-")
    if len(parts) < 3:
        raise ValueError(f"Cannot derive physical base ID from {specimen_id!r}")
    coating, level = parts[0], parts[1]
    if level == "0":
        if len(parts) < 4 or parts[3] not in BACKGROUND_SUFFIX_TO_LEVEL:
            raise ValueError(f"Invalid background-only specimen ID: {specimen_id!r}")
        level = BACKGROUND_SUFFIX_TO_LEVEL[parts[3]]
    return f"{coating}-{level}"


def load_metadata() -> pd.DataFrame:
    metadata_path = Path(METADATA_PATH)
    if not metadata_path.is_absolute():
        metadata_path = BASE_DIR / metadata_path
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata.csv not found: {metadata_path}")
    metadata = pd.read_csv(metadata_path)
    required = {"specimen_id", "image_path", "mask_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing columns: {sorted(missing)}")
    if len(metadata) != EXPECTED_IMAGES:
        raise ValueError(f"Expected {EXPECTED_IMAGES} metadata rows, found {len(metadata)}")
    if metadata[list(required)].isna().any().any():
        raise ValueError("metadata.csv contains missing specimen_id/image_path/mask_path")
    metadata = metadata.copy()
    metadata["specimen_id"] = metadata["specimen_id"].astype(str).str.strip()
    if metadata["specimen_id"].duplicated().any():
        raise ValueError("metadata.csv contains duplicate specimen_id values")
    return metadata


def load_and_validate_cv_splits(metadata: pd.DataFrame, verbose: bool = True) -> list[dict[str, Any]]:
    split_path = Path(CV_SPLITS_PATH)
    if not split_path.is_absolute():
        split_path = BASE_DIR / split_path
    if not split_path.is_file():
        raise FileNotFoundError(f"CV split file not found: {split_path}")
    with split_path.open("r", encoding="utf-8") as f:
        folds = json.load(f)
    if not isinstance(folds, list) or len(folds) != EXPECTED_FOLDS:
        raise ValueError(f"Expected {EXPECTED_FOLDS} CV folds in {split_path}, got {len(folds) if isinstance(folds, list) else type(folds)}")

    metadata_ids = set(metadata["specimen_id"])
    metadata_by_id = metadata.set_index("specimen_id")
    all_test_ids: set[str] = set()
    all_test_bases: set[str] = set()

    for fold_index, fold in enumerate(folds, start=1):
        if not isinstance(fold, dict):
            raise TypeError(f"Fold {fold_index} must be a JSON object")
        if int(fold.get("fold", fold_index - 1)) != fold_index - 1:
            raise ValueError(
                f"Fold order/index mismatch at position {fold_index}: "
                f"expected zero-based fold={fold_index - 1}, found {fold.get('fold')!r}"
            )
        for part in ("train", "val", "test"):
            if part not in fold or "specimens" not in fold[part]:
                raise KeyError(f"Fold {fold_index} is missing {part}.specimens")
            values = fold[part]["specimens"]
            if not isinstance(values, list) or not values:
                raise ValueError(f"Fold {fold_index} {part}.specimens must be a non-empty list")
            ids = [str(x).strip() for x in values]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Fold {fold_index} has duplicate {part} specimen IDs")
            unknown = set(ids) - metadata_ids
            if unknown:
                raise ValueError(f"Fold {fold_index} {part} has IDs absent from metadata: {sorted(unknown)[:8]}")
            fold[part]["specimens"] = ids

        train_ids = set(fold["train"]["specimens"])
        val_ids = set(fold["val"]["specimens"])
        test_ids = set(fold["test"]["specimens"])
        observed_counts = (len(train_ids), len(val_ids), len(test_ids))
        expected_counts = EXPECTED_CV_IMAGE_COUNTS[fold_index - 1]
        if observed_counts != expected_counts:
            raise ValueError(
                f"Fold {fold_index}: expected image counts train/val/test="
                f"{expected_counts}, found {observed_counts}"
            )
        background_counts = tuple(
            sum(1 for image_id in ids if image_id.split("-")[1] == "0")
            for ids in (train_ids, val_ids, test_ids)
        )
        expected_background_counts = (14, 2, 4)
        if background_counts != expected_background_counts:
            raise ValueError(
                f"Fold {fold_index}: expected background-only counts "
                f"{expected_background_counts}, found {background_counts}"
            )
        if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
            raise ValueError(f"Fold {fold_index} has image-level overlap among train/val/test")

        train_bases = {get_base_id(x) for x in train_ids}
        val_bases = {get_base_id(x) for x in val_ids}
        test_bases = {get_base_id(x) for x in test_ids}
        if train_bases & val_bases or train_bases & test_bases or val_bases & test_bases:
            raise ValueError(f"Fold {fold_index} has physical-base leakage among train/val/test")
        if (len(train_bases), len(val_bases), len(test_bases)) != (14, 2, 4):
            raise ValueError(
                f"Fold {fold_index} expected 14/2/4 physical bases for train/val/test, "
                f"got {len(train_bases)}/{len(val_bases)}/{len(test_bases)}"
            )

        # Ensure metadata filtering selects exactly the split's image rows.
        for part, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
            selected = metadata[metadata["specimen_id"].isin(ids)]
            if set(selected["specimen_id"]) != ids or len(selected) != len(ids):
                raise ValueError(f"Fold {fold_index} {part}: metadata filtering mismatch")

        if all_test_ids & test_ids:
            raise ValueError(f"Fold {fold_index}: test images overlap another fold")
        if all_test_bases & test_bases:
            raise ValueError(f"Fold {fold_index}: test physical bases overlap another fold")
        all_test_ids.update(test_ids)
        all_test_bases.update(test_bases)

        if verbose:
            print(
                f"CV fold {fold_index}: images train/val/test="
                f"{len(train_ids)}/{len(val_ids)}/{len(test_ids)}; "
                f"physical bases=14/2/4"
            )

    if len(all_test_ids) != EXPECTED_IMAGES:
        raise ValueError(f"Five test folds should cover 526 unique images exactly once; found {len(all_test_ids)}")
    if len(all_test_bases) != 20:
        raise ValueError(f"Five test folds should cover 20 physical bases exactly once; found {len(all_test_bases)}")
    return folds


def reduce_sum_count(local_sum: float, local_count: int, device: torch.device, backend: str) -> tuple[float, int]:
    reduction_device = device if backend == "nccl" else torch.device("cpu")
    values = torch.tensor([float(local_sum), float(local_count)], dtype=torch.float64, device=reduction_device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    total_count = int(values[1].item())
    if total_count <= 0:
        raise RuntimeError("Distributed reduction received zero samples")
    return float(values[0].item()), total_count


def synchronize_model_buffers(module: nn.Module, backend: str) -> None:
    """Use rank-0 BatchNorm running buffers for the common validation model."""
    for buffer in module.buffers():
        if backend == "nccl":
            dist.broadcast(buffer, src=0)
        else:
            cpu_buffer = buffer.detach().cpu().contiguous()
            dist.broadcast(cpu_buffer, src=0)
            buffer.copy_(cpu_buffer.to(device=buffer.device, dtype=buffer.dtype))


def broadcast_rank0_status(
    error_message: str | None, backend: str, device: torch.device, operation: str
) -> None:
    """Propagate rank-0 I/O failures so peer ranks do not hang in later collectives."""
    status: list[Any] = [None]
    if dist.get_rank() == 0:
        status[0] = {"ok": error_message is None, "error": error_message}
    dist.broadcast_object_list(
        status,
        src=0,
        device=device if backend == "nccl" else torch.device("cpu"),
    )
    if not status[0]["ok"]:
        raise RuntimeError(f"Rank-0 {operation} failed: {status[0]['error']}")


def ordered_metadata_rows(
    metadata: pd.DataFrame, specimen_ids: list[str], context: str
) -> pd.DataFrame:
    """Return metadata in the exact order declared by the split JSON."""
    indexed = metadata.set_index("specimen_id", drop=False)
    missing = [specimen_id for specimen_id in specimen_ids if specimen_id not in indexed.index]
    if missing:
        raise ValueError(f"{context}: specimen IDs missing from metadata: {missing[:8]}")
    return indexed.loc[specimen_ids].reset_index(drop=True)


def build_fold_datasets(fold_data: dict[str, Any], metadata: pd.DataFrame):
    train_ids = [str(x) for x in fold_data["train"]["specimens"]]
    val_ids = [str(x) for x in fold_data["val"]["specimens"]]
    train_meta = ordered_metadata_rows(metadata, train_ids, "train")
    val_meta = ordered_metadata_rows(metadata, val_ids, "validation")
    if len(train_meta) != len(train_ids) or len(val_meta) != len(val_ids):
        raise ValueError("Fold metadata filtering did not return the expected number of images")

    train_dataset = CorrosionDataset(
        train_meta["image_path"].tolist(),
        train_meta["mask_path"].tolist(),
        transform=get_train_transform(),
    )
    val_dataset = CorrosionDataset(
        val_meta["image_path"].tolist(),
        val_meta["mask_path"].tolist(),
        transform=get_val_transform(),
    )
    return train_dataset, val_dataset


def train_one_fold(
    rank: int,
    world_size: int,
    fold_index: int,
    fold_data: dict[str, Any],
    metadata: pd.DataFrame,
    seed: int,
    backend: str,
    output_dir: Path,
) -> dict[str, Any]:
    is_main = rank == 0
    device = torch.device(f"cuda:{rank}")
    # Rank-specific RNG seeds become fold_seed + rank inside set_seed();
    # the common DistributedSampler seed remains identical across ranks.
    fold_seed = int(seed + (fold_index - 1) * world_size)
    set_seed(fold_seed, rank)

    backbone = MODEL_CONFIGS["deeplabv3plus"].get("backbone", "mobilenet_v2")
    pretrained = bool(MODEL_CONFIGS["deeplabv3plus"].get("pretrained", True))
    learning_rate = float(MODEL_CONFIGS["deeplabv3plus"].get("learning_rate", LEARNING_RATE))
    weight_decay = float(MODEL_CONFIGS["deeplabv3plus"].get("weight_decay", WEIGHT_DECAY))
    batch_size = int(MODEL_CONFIGS["deeplabv3plus"].get("batch_size", BATCH_SIZE))
    if batch_size < 1:
        raise ValueError(f"Invalid DeepLabV3+ per-GPU batch size: {batch_size}")

    train_dataset, val_dataset = build_fold_datasets(fold_data, metadata)
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=fold_seed,
        drop_last=False,
    )
    # Unlike DistributedSampler(validation), this rank-strided subset does not
    # pad or repeat samples. Unequal validation loader lengths are safe because
    # we call model.module, not the DDP wrapper, during evaluation.
    val_indices = list(range(rank, len(val_dataset), world_size))
    val_subset = Subset(val_dataset, val_indices)

    train_generator = torch.Generator().manual_seed(fold_seed + rank)
    val_generator = torch.Generator().manual_seed(fold_seed + 10_000 + rank)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True,  # Retained to match the original 5-fold training protocol.
        worker_init_fn=worker_init_fn,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=worker_init_fn,
        generator=val_generator,
    )

    model = smp.DeepLabV3Plus(
        encoder_name=backbone,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=2,
    ).to(device)
    model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=False)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    checkpoint_path = output_dir / f"fold{fold_index}_best.pth"
    log_path = output_dir / f"fold{fold_index}_training_history.csv"
    if is_main:
        with log_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "learning_rate", "is_best"])
        print(
            f"\nDeepLabV3+ CV fold {fold_index} | train={len(train_dataset)} "
            f"val={len(val_dataset)} | per-GPU batch={batch_size} | seed={fold_seed}",
            flush=True,
        )

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    epochs_run = 0

    for epoch in range(1, EPOCHS + 1):
        epochs_run = epoch
        train_sampler.set_epoch(epoch - 1)
        model.train()
        train_loss_sum = 0.0
        train_sample_count = 0

        for images, masks in tqdm(
            train_loader,
            desc=f"Fold {fold_index} | Epoch {epoch}/{EPOCHS}",
            disable=not is_main,
            leave=False,
        ):
            images = images.to(device, non_blocking=True)
            if masks.ndim == 4 and masks.shape[1] == 1:
                masks = masks[:, 0]
            masks = masks.to(device=device, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if logits.shape[-2:] != masks.shape[-2:]:
                logits = F.interpolate(
                    logits, size=masks.shape[-2:], mode="bilinear", align_corners=False
                )
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            n = int(images.size(0))
            train_loss_sum += float(loss.item()) * n
            train_sample_count += n

        global_train_sum, global_train_count = reduce_sum_count(
            train_loss_sum, train_sample_count, device, backend
        )
        avg_train_loss = global_train_sum / global_train_count

        model.eval()
        synchronize_model_buffers(model.module, backend)
        val_loss_sum = 0.0
        val_sample_count = 0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device, non_blocking=True)
                if masks.ndim == 4 and masks.shape[1] == 1:
                    masks = masks[:, 0]
                masks = masks.to(device=device, dtype=torch.long, non_blocking=True)
                logits = model.module(images)
                if logits.shape[-2:] != masks.shape[-2:]:
                    logits = F.interpolate(
                        logits, size=masks.shape[-2:], mode="bilinear", align_corners=False
                    )
                loss = criterion(logits, masks)
                n = int(images.size(0))
                val_loss_sum += float(loss.item()) * n
                val_sample_count += n

        global_val_sum, global_val_count = reduce_sum_count(
            val_loss_sum, val_sample_count, device, backend
        )
        if global_val_count != len(val_dataset):
            raise RuntimeError(
                f"Fold {fold_index}: validation covered {global_val_count} samples, "
                f"but dataset contains {len(val_dataset)}"
            )
        avg_val_loss = global_val_sum / global_val_count
        if not np.isfinite(avg_val_loss):
            raise RuntimeError(f"Fold {fold_index}: non-finite validation loss at epoch {epoch}")

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            patience_counter = 0
            save_error = None
            if is_main:
                try:
                    atomic_torch_save(
                        {
                            "model": model.module.state_dict(),
                            "fold": fold_index,
                            "epoch": epoch,
                            "best_val_loss": best_val_loss,
                            "validation_metric": "sample_weighted_cross_entropy_no_padding",
                            "checkpoint_selection": "lowest_sample_weighted_validation_loss",
                            "early_stopping_metric": "sample_weighted_validation_loss",
                            "backbone": backbone,
                            "pretrained": pretrained,
                            "seed": fold_seed,
                            "world_size": world_size,
                            "per_gpu_batch_size": batch_size,
                            "learning_rate": learning_rate,
                            "weight_decay": weight_decay,
                            "epochs_configured": int(EPOCHS),
                            "patience_configured": int(PATIENCE),
                        },
                        checkpoint_path,
                    )
                except Exception as exc:  # Propagate the I/O failure to every rank.
                    save_error = f"{type(exc).__name__}: {exc}"
            broadcast_rank0_status(save_error, backend, device, "checkpoint save")
        else:
            patience_counter += 1

        if is_main:
            print(
                f"Fold {fold_index} | Epoch {epoch:03d}/{EPOCHS} | "
                f"Train CE={avg_train_loss:.6f} | Val CE={avg_val_loss:.6f} | "
                f"LR={current_lr:.3e} | Best={best_epoch}",
                flush=True,
            )
            try:
                with log_path.open("a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(
                        [epoch, avg_train_loss, avg_val_loss, current_lr, int(is_best)]
                    )
            except OSError as exc:
                print(f"WARNING: could not append training history CSV: {exc}", flush=True)

        # All ranks receive the same globally reduced validation loss and
        # therefore take the same early-stopping branch.
        if patience_counter >= PATIENCE:
            if is_main:
                print(f"Fold {fold_index}: early stopping at epoch {epoch}; best={best_epoch}")
            break

    dist.barrier()
    checkpoint_error = None
    if is_main and (best_epoch == 0 or not checkpoint_path.is_file()):
        checkpoint_error = f"Fold {fold_index}: no valid best checkpoint was saved"
    broadcast_rank0_status(checkpoint_error, backend, device, "final checkpoint verification")

    result = {
        "fold": fold_index,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "best_val_loss": float(best_val_loss),
        "n_train_images": len(train_dataset),
        "n_val_images": len(val_dataset),
        "seed": fold_seed,
        "checkpoint": str(checkpoint_path),
    }

    del model, optimizer, scheduler, train_loader, val_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def ddp_worker(
    rank: int, world_size: int, folds_to_run: list[int], seed: int, backend: str
) -> None:
    setup_ddp(rank, world_size, backend)
    try:
        metadata = load_metadata()
        folds = load_and_validate_cv_splits(metadata, verbose=False)
        run_dir = output_root()
        summary_path = run_dir / "deeplabv3plus_cv_training_summary.json"
        if rank == 0 and summary_path.is_file():
            with summary_path.open("r", encoding="utf-8") as f:
                summary_results = json.load(f)
            if not isinstance(summary_results, list):
                raise ValueError(f"Existing summary is not a JSON list: {summary_path}")
        else:
            summary_results = []

        for fold_index in folds_to_run:
            result = train_one_fold(
                rank=rank,
                world_size=world_size,
                fold_index=fold_index,
                fold_data=folds[fold_index - 1],
                metadata=metadata,
                seed=seed,
                backend=backend,
                output_dir=run_dir,
            )
            summary_error = None
            if rank == 0:
                try:
                    summary_results = [
                        item for item in summary_results if int(item.get("fold", -1)) != fold_index
                    ]
                    summary_results.append(result)
                    summary_results.sort(key=lambda item: int(item["fold"]))
                    atomic_json_save(summary_results, summary_path)
                    print(f"Fold {fold_index} result committed to {summary_path}")
                except Exception as exc:
                    summary_error = f"{type(exc).__name__}: {exc}"
            broadcast_rank0_status(
                summary_error, backend, torch.device(f"cuda:{rank}"), "summary write"
            )

        if rank == 0:
            completed = sorted(int(item["fold"]) for item in summary_results)
            print(f"\nDeepLabV3+ CV completed folds in summary: {completed}")
    finally:
        cleanup_ddp()


def parse_args() -> argparse.Namespace:
    default_backend = "gloo" if os.name == "nt" else "nccl"
    parser = argparse.ArgumentParser(description="Checked 5-fold DDP trainer for DeepLabV3+.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default=default_backend)
    parser.add_argument("--master-port", type=int, default=12356)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument(
        "--folds", nargs="+", type=int, choices=range(1, EXPECTED_FOLDS + 1),
        default=list(range(1, EXPECTED_FOLDS + 1)),
        help="CV folds to train. Use this to run unfinished folds without deleting completed ones.",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace outputs only for the folds listed in --folds (never deletes other folds).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = load_metadata()
    folds = load_and_validate_cv_splits(metadata)

    if len(args.folds) != len(set(args.folds)):
        raise ValueError("--folds contains duplicate fold numbers")
    selected_folds = sorted(args.folds)
    hparams = validate_hyperparameters(args.world_size)

    if args.validate_only:
        print(f"CV validate-only complete. Selected folds: {selected_folds}. No training was started.")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; this script requires CUDA GPUs")
    if args.world_size < 2:
        raise ValueError("DDP requires --world-size >= 2")
    if torch.cuda.device_count() < args.world_size:
        raise RuntimeError(
            f"Requested world_size={args.world_size}, but only {torch.cuda.device_count()} GPUs are visible"
        )
    if not 1 <= args.master_port <= 65535:
        raise ValueError("--master-port must be in 1..65535")
    if args.backend == "nccl" and os.name == "nt":
        raise RuntimeError("NCCL is unavailable in native Windows PyTorch; use --backend gloo")

    run_dir = output_root()
    run_dir.mkdir(parents=True, exist_ok=True)
    existing = [
        fold for fold in selected_folds
        if (run_dir / f"fold{fold}_best.pth").exists()
    ]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Checkpoint(s) already exist for selected fold(s) {existing} in {run_dir}. "
            "Choose only unfinished folds with --folds, or use --overwrite to replace "
            "the selected folds only."
        )
    if args.overwrite:
        for fold in selected_folds:
            for name in (
                f"fold{fold}_best.pth",
                f"fold{fold}_training_history.csv",
            ):
                target = run_dir / name
                if target.exists():
                    target.unlink()

    # Remove stale summary entries for any folds about to be retrained. The
    # worker will append the new result only after that fold finishes cleanly.
    summary_path = run_dir / "deeplabv3plus_cv_training_summary.json"
    if summary_path.is_file():
        with summary_path.open("r", encoding="utf-8") as f:
            existing_summary = json.load(f)
        if not isinstance(existing_summary, list):
            raise ValueError(f"Existing summary is not a JSON list: {summary_path}")
        retained_summary = [
            item for item in existing_summary
            if int(item.get("fold", -1)) not in selected_folds
        ]
        if len(retained_summary) != len(existing_summary):
            atomic_json_save(retained_summary, summary_path)

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args.master_port)
    print(
        f"Starting checked DeepLabV3+ CV DDP | selected folds={selected_folds} "
        f"| world_size={args.world_size} | backend={args.backend} "
        f"| per-GPU batch={hparams['batch_size']} "
        f"| global batch={hparams['batch_size'] * args.world_size} "
        f"| LR={hparams['learning_rate']:.8g} | WD={hparams['weight_decay']:.8g}"
    )
    mp.spawn(
        ddp_worker,
        args=(args.world_size, selected_folds, args.seed, args.backend),
        nprocs=args.world_size,
        join=True,
    )

if __name__ == "__main__":
    mp.freeze_support()
    main()
