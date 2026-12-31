"""Train SegFormer MiT-B0 with five-fold cross-validation using DDP.

Protocol used by this script
----------------------------
- Five-fold CV split definitions and specimen ordering are read from configs.CV_SPLITS_PATH.
- Model: SegformerForSemanticSegmentation, two semantic classes.
- Loss: pixel-wise CrossEntropyLoss.
- Optimizer/scheduler: AdamW / CosineAnnealingLR.
- Primary checkpoint selection: lowest sample-weighted validation loss.
- Early stopping: validation-loss patience, matching the original SegFormer
  training protocol while correcting the DDP sampler-seed issue.
- Validation Dice is monitored on corrosion-containing images only, but is not
  used for checkpoint selection or early stopping.
- All validation images are evaluated exactly once per epoch. Validation uses
  non-padding rank shards and the unwrapped model after synchronizing buffers.
- Training uses the same DistributedSampler seed on every rank, while Python,
  NumPy, PyTorch and DataLoader-worker RNG seeds remain rank-specific.
- Training DataLoader drop_last=True is retained from the supplied 5-fold
  SegFormer and native Mask2Former trainers for protocol consistency.

Outputs are written to a new directory named
    <SAVE_DIR>/segformer_cv_corrected_loss/
so existing historical checkpoints/results are not overwritten.

Example (Windows, four GPUs):
    python train_segformer_ddp_final.py --folds 1 2 3 4 5 --world-size 4 --backend gloo

Run from the project environment where `configs`, `shared_utils`, and the
Hugging Face/PyTorch dependencies are available.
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
from transformers import SegformerForSemanticSegmentation


def find_project_root() -> Path:
    """Find the project root containing both shared_utils/ and configs."""
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if (candidate / "shared_utils").is_dir() and (candidate / "configs").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate the project root containing shared_utils/ and configs/. "
        "Place this script in the project root or one of its subdirectories."
    )


BASE_DIR = find_project_root()
sys.path.insert(0, str(BASE_DIR))

from configs import (  # noqa: E402
    BATCH_SIZE,
    CV_SPLITS_PATH,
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


# Do not write to the old `segformer/` or experimental `segformer_dice_try/` dirs.
DEFAULT_OUTPUT_DIR = Path(SAVE_DIR) / "segformer_cv_corrected_loss"

# Established background-image to physical-specimen mapping from this project.
BACKGROUND_SUFFIX_TO_LEVEL = {
    "A": "0.03",
    "B": "0.1",
    "C": "0.3",
    "D": "1",
    "E": "3",
}
EXPECTED_METADATA_ROWS = 526
EXPECTED_PHYSICAL_SPECIMENS = 20


# ---------------------------------------------------------------------------
# Reproducibility and DDP helpers
# ---------------------------------------------------------------------------
def set_seed(base_fold_seed: int, rank: int) -> int:
    """Use shared fold seed + rank-specific process RNG seed."""
    process_seed = int(base_fold_seed) + int(rank)
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    torch.cuda.manual_seed_all(process_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return process_seed


def worker_init_fn(worker_id: int) -> None:
    """Seed NumPy/Python inside each DataLoader worker from its Torch seed."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    try:
        import cv2
        cv2.setNumThreads(0)
    except ImportError:
        pass


def setup_ddp(rank: int, world_size: int, backend: str) -> None:
    """Follow the known-working project order: init Gloo/NCCL, then set device."""
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_ddp() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def reduce_sum_count(
    local_sum: float,
    local_count: int,
    device: torch.device,
    backend: str,
) -> tuple[float, int]:
    """All-reduce a sum/count pair; every rank must call this in the same order."""
    reduction_device = device if backend == "nccl" else torch.device("cpu")
    values = torch.tensor(
        [float(local_sum), float(local_count)],
        dtype=torch.float64,
        device=reduction_device,
    )
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    total_count = int(round(float(values[1].item())))
    if total_count == 0:
        return float("nan"), 0
    return float((values[0] / values[1]).item()), total_count


def synchronize_model_buffers(module: nn.Module, backend: str) -> None:
    """Broadcast rank-0 buffers before non-DDP validation (SegFormer has BatchNorm)."""
    for buffer in module.buffers():
        if backend == "nccl":
            dist.broadcast(buffer, src=0)
        else:
            # Gloo is used on native Windows. Broadcast CPU copies, then restore
            # the synchronized values to each rank's device.
            cpu_buffer = buffer.detach().cpu()
            dist.broadcast(cpu_buffer, src=0)
            buffer.copy_(cpu_buffer.to(device=buffer.device, dtype=buffer.dtype))


def resolve_config_file(value: Any, label: str) -> Path:
    """Resolve an absolute or project-relative config file path."""
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
        return path
    candidates = (Path.cwd() / path, BASE_DIR / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find {label}: {value!r}. Checked: "
        + "; ".join(str(p) for p in candidates)
    )


def normalize_mask_batch(masks: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Convert dataset masks to (B,H,W) long class IDs for CrossEntropyLoss."""
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3:
        raise ValueError(
            "Expected masks with shape (B,H,W) or (B,1,H,W), "
            f"received {tuple(masks.shape)}."
        )
    masks = masks.to(device=device, dtype=torch.long, non_blocking=True)
    # A two-class SegFormer target must contain only background/corrosion IDs.
    if masks.numel() > 0:
        min_value = int(masks.min().item())
        max_value = int(masks.max().item())
        if min_value < 0 or max_value > 1:
            raise ValueError(
                "SegFormer expects binary class-index masks with values 0/1; "
                f"observed range [{min_value}, {max_value}]. Check CorrosionDataset."
            )
    return masks


# ---------------------------------------------------------------------------
# Dataset / split validation
# ---------------------------------------------------------------------------
def basename(path_value: Any) -> str:
    return str(path_value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def get_base_id(specimen_id: str) -> str:
    """Derive the physical specimen ID, including the established clean-image map."""
    parts = str(specimen_id).strip().split("-")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse image-level specimen_id: {specimen_id!r}")

    coating, defect_level = parts[0], parts[1]
    if defect_level == "0":
        if len(parts) < 4:
            raise ValueError(f"Background specimen ID has no mapping suffix: {specimen_id!r}")
        suffix = parts[3]
        if suffix not in BACKGROUND_SUFFIX_TO_LEVEL:
            raise ValueError(
                f"Unknown background suffix {suffix!r} in specimen_id {specimen_id!r}."
            )
        defect_level = BACKGROUND_SUFFIX_TO_LEVEL[suffix]
    return f"{coating}-{defect_level}"


def load_cv_data() -> tuple[list[dict[str, Any]], pd.DataFrame, Path, Path]:
    split_path = resolve_config_file(CV_SPLITS_PATH, "CV split JSON")
    metadata_path = resolve_config_file(METADATA_PATH, "metadata CSV")

    with split_path.open("r", encoding="utf-8") as handle:
        splits = json.load(handle)
    if not isinstance(splits, list) or len(splits) != 5:
        raise ValueError(f"Expected exactly five CV folds in {split_path}.")

    metadata = pd.read_csv(metadata_path)
    required = {"specimen_id", "image_path", "mask_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing columns: {sorted(missing)}")
    if len(metadata) != EXPECTED_METADATA_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_METADATA_ROWS} metadata rows, found {len(metadata)}."
        )
    metadata = metadata.copy()
    for column in ("specimen_id", "image_path", "mask_path"):
        if metadata[column].isna().any():
            raise ValueError(f"metadata.csv contains missing values in {column!r}.")
        metadata[column] = metadata[column].astype(str).str.strip()
    if metadata["specimen_id"].duplicated().any():
        duplicates = metadata.loc[metadata["specimen_id"].duplicated(), "specimen_id"].tolist()
        raise ValueError(f"metadata.csv contains duplicate specimen_id values: {duplicates[:10]}")
    for column in ("image_path", "mask_path"):
        if metadata[column].map(basename).duplicated().any():
            duplicates = metadata.loc[
                metadata[column].map(basename).duplicated(), column
            ].tolist()
            raise ValueError(f"metadata.csv contains duplicate {column} entries: {duplicates[:10]}")
    return splits, metadata, split_path, metadata_path


def ordered_metadata_rows(
    metadata: pd.DataFrame,
    image_ids: list[str],
    split_section: dict[str, Any],
    label: str,
) -> pd.DataFrame:
    """Return rows in exact CV-JSON order and verify optional JSON path arrays."""
    ids = [str(value).strip() for value in image_ids]
    if not ids:
        raise ValueError(f"{label}: specimen list is empty.")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label}: duplicate image-level specimen IDs.")

    indexed = metadata.set_index("specimen_id", drop=False)
    missing = [value for value in ids if value not in indexed.index]
    if missing:
        raise ValueError(f"{label}: IDs missing from metadata.csv: {missing[:10]}")
    rows = indexed.loc[ids].reset_index(drop=True)

    # If JSON stores aligned image/mask lists, check them against metadata.
    for split_key, metadata_key in (("images", "image_path"), ("masks", "mask_path")):
        expected = split_section.get(split_key)
        if expected is None:
            continue
        if not isinstance(expected, list) or len(expected) != len(rows):
            raise ValueError(
                f"{label}: {split_key} must be a list aligned with specimens "
                f"({len(rows)} entries)."
            )
        for image_id, split_path, metadata_path in zip(
            ids, expected, rows[metadata_key].tolist()
        ):
            if basename(split_path) != basename(metadata_path):
                raise ValueError(
                    f"{label}: {split_key} path mismatch for {image_id}: "
                    f"JSON={split_path!r}, metadata={metadata_path!r}"
                )
    return rows


def validate_cv_protocol(
    splits: list[dict[str, Any]], metadata: pd.DataFrame
) -> dict[str, Any]:
    """Validate image-level and physical-specimen separation across all five folds."""
    metadata_ids = set(metadata["specimen_id"].astype(str))
    metadata_base_ids = {get_base_id(value) for value in metadata_ids}
    if len(metadata_base_ids) != EXPECTED_PHYSICAL_SPECIMENS:
        raise ValueError(
            f"Expected {EXPECTED_PHYSICAL_SPECIMENS} physical base specimens, "
            f"found {len(metadata_base_ids)} after applying the established ID mapping."
        )

    fold_test_ids_seen: set[str] = set()
    fold_test_bases_seen: set[str] = set()
    fold_summaries: list[dict[str, Any]] = []
    expected_fold_indices = set(range(5))
    found_fold_indices = {int(fold.get("fold", -1)) for fold in splits}
    if found_fold_indices != expected_fold_indices:
        raise ValueError(
            "CV JSON fold fields must be exactly 0,1,2,3,4 (zero-based); "
            f"found {sorted(found_fold_indices)}."
        )

    for fold in sorted(splits, key=lambda item: int(item["fold"])):
        fold_number = int(fold["fold"]) + 1
        part_rows: dict[str, pd.DataFrame] = {}
        part_ids: dict[str, set[str]] = {}
        part_bases: dict[str, set[str]] = {}
        for part in ("train", "val", "test"):
            section = fold.get(part)
            if not isinstance(section, dict) or not isinstance(section.get("specimens"), list):
                raise ValueError(f"Fold {fold_number}: missing {part}/specimens list.")
            rows = ordered_metadata_rows(
                metadata, section["specimens"], section, f"fold {fold_number} {part}"
            )
            ids = set(rows["specimen_id"].astype(str))
            bases = {get_base_id(value) for value in ids}
            part_rows[part] = rows
            part_ids[part] = ids
            part_bases[part] = bases

        # A complete fold must partition all metadata images into train/val/test.
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap_ids = part_ids[left] & part_ids[right]
            if overlap_ids:
                raise ValueError(
                    f"Fold {fold_number}: image-level overlap between {left}/{right}: "
                    f"{sorted(overlap_ids)[:10]}"
                )
            overlap_bases = part_bases[left] & part_bases[right]
            if overlap_bases:
                raise ValueError(
                    f"Fold {fold_number}: physical-specimen leakage between {left}/{right}: "
                    f"{sorted(overlap_bases)}"
                )

        fold_union = part_ids["train"] | part_ids["val"] | part_ids["test"]
        if fold_union != metadata_ids:
            raise ValueError(
                f"Fold {fold_number}: train/val/test do not partition all metadata IDs. "
                f"Missing={len(metadata_ids - fold_union)}, extra={len(fold_union - metadata_ids)}."
            )

        test_ids = part_ids["test"]
        test_bases = part_bases["test"]
        duplicate_test_ids = fold_test_ids_seen & test_ids
        duplicate_test_bases = fold_test_bases_seen & test_bases
        if duplicate_test_ids:
            raise ValueError(
                f"Image IDs appear in test sets of multiple folds: {sorted(duplicate_test_ids)[:10]}"
            )
        if duplicate_test_bases:
            raise ValueError(
                "Physical specimens appear in test sets of multiple folds: "
                f"{sorted(duplicate_test_bases)}"
            )
        fold_test_ids_seen.update(test_ids)
        fold_test_bases_seen.update(test_bases)

        fold_summaries.append(
            {
                "fold": fold_number,
                "train_images": len(part_ids["train"]),
                "val_images": len(part_ids["val"]),
                "test_images": len(part_ids["test"]),
                "train_base_specimens": len(part_bases["train"]),
                "val_base_specimens": len(part_bases["val"]),
                "test_base_specimens": len(part_bases["test"]),
            }
        )

    if fold_test_ids_seen != metadata_ids:
        raise ValueError(
            "The five test folds must cover every metadata image exactly once. "
            f"Missing={len(metadata_ids - fold_test_ids_seen)}, "
            f"extra={len(fold_test_ids_seen - metadata_ids)}."
        )
    if fold_test_bases_seen != metadata_base_ids:
        raise ValueError("The five test folds do not cover all physical specimens exactly once.")

    return {
        "metadata_images": len(metadata_ids),
        "physical_base_specimens": len(metadata_base_ids),
        "test_images_across_folds": len(fold_test_ids_seen),
        "test_base_specimens_across_folds": len(fold_test_bases_seen),
        "folds": fold_summaries,
    }


def get_training_config(world_size: int) -> dict[str, Any]:
    """Read and validate SegFormer settings, checking parity with Mask2Former."""
    if "segformer" not in MODEL_CONFIGS:
        raise KeyError("configs.MODEL_CONFIGS has no 'segformer' entry.")
    if "mask2former" not in MODEL_CONFIGS:
        raise KeyError(
            "configs.MODEL_CONFIGS has no 'mask2former' entry, so matched "
            "SegFormer/Mask2Former hyperparameters cannot be verified."
        )

    seg_cfg = MODEL_CONFIGS["segformer"]
    m2f_cfg = MODEL_CONFIGS["mask2former"]
    seg_values = {
        "batch_size_per_gpu": int(seg_cfg.get("batch_size", BATCH_SIZE)),
        "learning_rate": float(seg_cfg.get("learning_rate", LEARNING_RATE)),
        "weight_decay": float(seg_cfg.get("weight_decay", WEIGHT_DECAY)),
    }
    m2f_values = {
        "batch_size_per_gpu": int(m2f_cfg.get("batch_size", BATCH_SIZE)),
        "learning_rate": float(m2f_cfg.get("learning_rate", LEARNING_RATE)),
        "weight_decay": float(m2f_cfg.get("weight_decay", WEIGHT_DECAY)),
    }
    mismatches = {
        key: (seg_values[key], m2f_values[key])
        for key in seg_values
        if seg_values[key] != m2f_values[key]
    }
    if mismatches:
        details = "; ".join(
            f"{key}: SegFormer={left}, Mask2Former={right}"
            for key, (left, right) in mismatches.items()
        )
        raise ValueError(
            "SegFormer and Mask2Former training hyperparameters are not matched: " + details
        )

    if seg_values["batch_size_per_gpu"] < 1:
        raise ValueError("Per-GPU batch size must be >= 1.")
    if seg_values["learning_rate"] <= 0 or seg_values["weight_decay"] < 0:
        raise ValueError("Invalid SegFormer learning rate or weight decay.")
    if int(EPOCHS) < 1 or int(PATIENCE) < 1 or int(NUM_WORKERS) < 0:
        raise ValueError("EPOCHS/PATIENCE must be >=1 and NUM_WORKERS must be >=0.")

    return {
        "model_name": seg_cfg.get("model_name", "nvidia/mit-b0"),
        **seg_values,
        "epochs": int(EPOCHS),
        "early_stopping_patience": int(PATIENCE),
        "num_workers": int(NUM_WORKERS),
        "world_size": int(world_size),
        "global_batch_size": seg_values["batch_size_per_gpu"] * int(world_size),
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "loss": "CrossEntropyLoss",
        "checkpoint_selection": "lowest_sample_weighted_validation_loss",
        "early_stopping_metric": "sample_weighted_validation_loss",
        "validation_dice_role": "monitor_only_corrosion_images",
        "train_sampler_seed": "shared_across_ranks_per_fold",
        "validation_sampler": "non_padding_rank_strided_shards",
        "train_dataloader_drop_last": True,
    }


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class SegFormerTrainer:
    def __init__(
        self,
        rank: int,
        world_size: int,
        backend: str,
        base_seed: int,
        splits: list[dict[str, Any]],
        metadata: pd.DataFrame,
        output_dir: Path,
        training_config: dict[str, Any],
    ) -> None:
        self.rank = rank
        self.world_size = world_size
        self.backend = backend
        self.base_seed = int(base_seed)
        self.cv_splits = splits
        self.metadata = metadata
        self.output_dir = output_dir
        self.device = torch.device(f"cuda:{rank}")
        self.is_main = rank == 0

        seg_cfg = MODEL_CONFIGS["segformer"]
        self.model_name = str(seg_cfg.get("model_name", "nvidia/mit-b0"))
        self.learning_rate = float(training_config["learning_rate"])
        self.weight_decay = float(training_config["weight_decay"])
        self.batch_size = int(training_config["batch_size_per_gpu"])

    def create_model(self) -> nn.Module:
        model = SegformerForSemanticSegmentation.from_pretrained(
            self.model_name,
            num_labels=2,
            ignore_mismatched_sizes=True,
        )
        if int(model.config.num_labels) != 2:
            raise RuntimeError(
                f"Expected a two-class SegFormer, got num_labels={model.config.num_labels}."
            )
        return model.to(self.device)

    def create_dataloaders(
        self,
        train_meta: pd.DataFrame,
        val_meta: pd.DataFrame,
        fold_seed: int,
    ) -> tuple[DataLoader, DataLoader, DistributedSampler, Subset]:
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

        # All ranks use the same fold_seed. DistributedSampler creates one
        # global permutation and assigns a distinct shard to each rank.
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=True,
            seed=fold_seed,
            drop_last=False,
        )
        train_generator = torch.Generator().manual_seed(fold_seed + self.rank)
        val_generator = torch.Generator().manual_seed(fold_seed + 10_000 + self.rank)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            sampler=train_sampler,
            num_workers=int(NUM_WORKERS),
            pin_memory=True,
            drop_last=True,
            worker_init_fn=worker_init_fn,
            generator=train_generator,
            persistent_workers=False,
        )

        # Non-padding validation: each validation image appears on exactly one
        # rank. Different ranks may have different batch counts, so validation
        # below must call model.module (not the DDP wrapper) and then all ranks
        # must participate in the same explicit reductions.
        val_indices = list(range(self.rank, len(val_dataset), self.world_size))
        val_subset = Subset(val_dataset, val_indices)
        val_loader = DataLoader(
            val_subset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=int(NUM_WORKERS),
            pin_memory=True,
            drop_last=False,
            worker_init_fn=worker_init_fn,
            generator=val_generator,
            persistent_workers=False,
        )

        if len(train_loader) == 0:
            raise RuntimeError(
                f"Training loader is empty for fold data size {len(train_dataset)}; "
                f"world_size={self.world_size}, per-GPU batch={self.batch_size}."
            )
        return train_loader, val_loader, train_sampler, val_subset

    def train_fold(self, fold_data: dict[str, Any]) -> dict[str, Any]:
        fold_number = int(fold_data["fold"]) + 1
        fold_seed = self.base_seed + (fold_number - 1) * self.world_size
        process_seed = set_seed(fold_seed, self.rank)

        train_meta = ordered_metadata_rows(
            self.metadata,
            fold_data["train"]["specimens"],
            fold_data["train"],
            f"fold {fold_number} train",
        )
        val_meta = ordered_metadata_rows(
            self.metadata,
            fold_data["val"]["specimens"],
            fold_data["val"],
            f"fold {fold_number} validation",
        )
        test_meta = ordered_metadata_rows(
            self.metadata,
            fold_data["test"]["specimens"],
            fold_data["test"],
            f"fold {fold_number} test",
        )

        train_loader, val_loader, train_sampler, val_subset = self.create_dataloaders(
            train_meta, val_meta, fold_seed
        )
        train_dataset_count = len(train_meta)
        val_dataset_count = len(val_meta)

        if self.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        if self.is_main:
            print("\n" + "=" * 74)
            print(f"SegFormer MiT-B0 | corrected five-fold CV | Fold {fold_number}")
            print("=" * 74)
            print(
                f"Train/validation/test images: {len(train_meta)}/"
                f"{len(val_meta)}/{len(test_meta)}"
            )
            print(
                f"Physical base specimens: train={len({get_base_id(x) for x in train_meta['specimen_id']})}, "
                f"val={len({get_base_id(x) for x in val_meta['specimen_id']})}, "
                f"test={len({get_base_id(x) for x in test_meta['specimen_id']})}"
            )
            print(
                f"Fold sampler seed (shared): {fold_seed} | process RNG seed (rank {self.rank}): "
                f"{process_seed}"
            )
            print(
                f"Train sampler padding: {train_sampler.total_size - train_dataset_count} | "
                f"validation images assigned to this rank: {len(val_subset)}"
            )
            print(
                f"Per-GPU batch={self.batch_size} | nominal global batch="
                f"{self.batch_size * self.world_size} | LR={self.learning_rate:g} | "
                f"WD={self.weight_decay:g}"
            )
            print(
                "Checkpoint selection: lowest sample-weighted validation loss; "
                "early stopping on validation loss; Dice is monitor-only."
            )

        model = self.create_model()
        model = DDP(
            model,
            device_ids=[self.rank],
            output_device=self.rank,
            broadcast_buffers=True,
            find_unused_parameters=False,
        )
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(EPOCHS))

        checkpoint_path = self.output_dir / f"fold{fold_number}_best.pth"
        history_path = self.output_dir / f"fold{fold_number}_training_history.csv"
        history_fields = [
            "epoch",
            "train_loss",
            "val_loss",
            "val_dice_corrosion_only",
            "val_corrosion_image_count",
            "learning_rate",
            "is_best_loss",
            "patience_counter",
        ]

        best_val_loss = float("inf")
        best_val_dice_at_best_loss = float("nan")
        best_epoch_by_loss = 0
        best_val_dice_observed = float("nan")
        best_epoch_by_dice = 0
        patience_counter = 0
        epochs_run = 0

        history_handle = None
        history_writer = None
        if self.is_main:
            history_handle = history_path.open("w", newline="", encoding="utf-8")
            history_writer = csv.DictWriter(history_handle, fieldnames=history_fields)
            history_writer.writeheader()
            history_handle.flush()

        try:
            for epoch_index in range(int(EPOCHS)):
                epoch_number = epoch_index + 1
                epochs_run = epoch_number
                train_sampler.set_epoch(epoch_index)
                model.train()
                local_train_sum = 0.0
                local_train_count = 0

                train_iterator = tqdm(
                    train_loader,
                    desc=f"Fold {fold_number} | epoch {epoch_number}/{EPOCHS}",
                    disable=not self.is_main,
                    leave=False,
                )
                for images, masks in train_iterator:
                    images = images.to(self.device, non_blocking=True)
                    masks = normalize_mask_batch(masks, self.device)

                    optimizer.zero_grad(set_to_none=True)
                    outputs = model(pixel_values=images)
                    logits = F.interpolate(
                        outputs.logits,
                        size=masks.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                    loss = criterion(logits, masks)
                    if not torch.isfinite(loss).item():
                        raise RuntimeError(
                            f"Non-finite training loss in fold {fold_number}, epoch {epoch_number}."
                        )
                    loss.backward()
                    optimizer.step()

                    batch_size_now = int(images.shape[0])
                    local_train_sum += float(loss.detach().item()) * batch_size_now
                    local_train_count += batch_size_now

                avg_train_loss, global_train_count = reduce_sum_count(
                    local_train_sum, local_train_count, self.device, self.backend
                )
                if global_train_count == 0 or not np.isfinite(avg_train_loss):
                    raise RuntimeError(f"Fold {fold_number}: no valid training samples were processed.")

                # Evaluate each validation image exactly once. SegFormer has
                # BatchNorm buffers, so synchronize them from rank 0 first.
                model.eval()
                synchronize_model_buffers(model.module, self.backend)
                local_val_loss_sum = 0.0
                local_val_count = 0
                local_val_dice_sum = 0.0
                local_val_dice_count = 0

                with torch.no_grad():
                    for images, masks in val_loader:
                        images = images.to(self.device, non_blocking=True)
                        masks = normalize_mask_batch(masks, self.device)
                        outputs = model.module(pixel_values=images)
                        logits = F.interpolate(
                            outputs.logits,
                            size=masks.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )
                        val_loss = criterion(logits, masks)
                        if not torch.isfinite(val_loss).item():
                            raise RuntimeError(
                                f"Non-finite validation loss in fold {fold_number}, epoch {epoch_number}."
                            )

                        batch_size_now = int(images.shape[0])
                        local_val_loss_sum += float(val_loss.item()) * batch_size_now
                        local_val_count += batch_size_now

                        predictions = logits.argmax(dim=1)
                        for prediction, target in zip(predictions, masks):
                            # Background-only validation images remain in CE
                            # validation loss but are excluded from foreground Dice.
                            if int((target == 1).sum().item()) == 0:
                                continue
                            tp = int(((prediction == 1) & (target == 1)).sum().item())
                            fp = int(((prediction == 1) & (target == 0)).sum().item())
                            fn = int(((prediction == 0) & (target == 1)).sum().item())
                            dice = 2.0 * tp / (2.0 * tp + fp + fn + 1e-7)
                            local_val_dice_sum += float(dice)
                            local_val_dice_count += 1

                # All ranks call both reductions unconditionally. This avoids
                # deadlock when one rank's shard has zero corrosion images.
                avg_val_loss, global_val_count = reduce_sum_count(
                    local_val_loss_sum, local_val_count, self.device, self.backend
                )
                avg_val_dice, global_val_dice_count = reduce_sum_count(
                    local_val_dice_sum, local_val_dice_count, self.device, self.backend
                )
                if global_val_count != val_dataset_count:
                    raise RuntimeError(
                        f"Fold {fold_number}: validation evaluated {global_val_count} images, "
                        f"expected {val_dataset_count}."
                    )
                if not np.isfinite(avg_val_loss):
                    raise RuntimeError(f"Fold {fold_number}: validation loss is not finite.")
                if global_val_dice_count == 0:
                    avg_val_dice = float("nan")

                scheduler.step()
                current_lr = float(optimizer.param_groups[0]["lr"])

                is_best_loss = avg_val_loss < best_val_loss
                if is_best_loss:
                    best_val_loss = avg_val_loss
                    best_val_dice_at_best_loss = avg_val_dice
                    best_epoch_by_loss = epoch_number
                    patience_counter = 0
                else:
                    patience_counter += 1

                if np.isfinite(avg_val_dice) and (
                    not np.isfinite(best_val_dice_observed) or avg_val_dice > best_val_dice_observed
                ):
                    best_val_dice_observed = avg_val_dice
                    best_epoch_by_dice = epoch_number

                if is_best_loss:
                    if self.is_main:
                        checkpoint = {
                            "model": model.module.state_dict(),
                            "model_name": self.model_name,
                            "training_objective": "pixelwise_cross_entropy",
                            "num_labels": 2,
                            "fold": fold_number,
                            "epoch": epoch_number,
                            "best_epoch_by_loss": best_epoch_by_loss,
                            "best_val_loss": float(best_val_loss),
                            "val_dice_at_best_loss": (
                                float(best_val_dice_at_best_loss)
                                if np.isfinite(best_val_dice_at_best_loss)
                                else None
                            ),
                            "best_val_dice_observed": (
                                float(best_val_dice_observed)
                                if np.isfinite(best_val_dice_observed)
                                else None
                            ),
                            "best_epoch_by_dice_observed": best_epoch_by_dice,
                            "checkpoint_selection": "lowest_sample_weighted_validation_loss",
                            "early_stopping_metric": "sample_weighted_validation_loss",
                            "base_seed": self.base_seed,
                            "fold_seed": fold_seed,
                            "process_seed_rank0": fold_seed,
                            "sampler_seed": fold_seed,
                            "world_size": self.world_size,
                            "per_gpu_batch_size": self.batch_size,
                            "global_batch_size_nominal": self.batch_size * self.world_size,
                            "learning_rate": self.learning_rate,
                            "weight_decay": self.weight_decay,
                            "epochs_configured": int(EPOCHS),
                            "patience_configured": int(PATIENCE),
                            "train_dataloader_drop_last": True,
                            "validation_sampler": "non_padding_rank_strided_shards",
                        }
                        temp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
                        torch.save(checkpoint, temp_path)
                        os.replace(temp_path, checkpoint_path)
                    # All ranks know is_best_loss from the globally reduced
                    # validation loss. Wait for rank 0 to finish the atomic save.
                    dist.barrier()

                if self.is_main:
                    row = {
                        "epoch": epoch_number,
                        "train_loss": avg_train_loss,
                        "val_loss": avg_val_loss,
                        "val_dice_corrosion_only": avg_val_dice,
                        "val_corrosion_image_count": global_val_dice_count,
                        "learning_rate": current_lr,
                        "is_best_loss": int(is_best_loss),
                        "patience_counter": patience_counter,
                    }
                    history_writer.writerow(row)
                    history_handle.flush()
                    dice_text = (
                        f"{avg_val_dice * 100.0:.2f}%" if np.isfinite(avg_val_dice) else "n/a"
                    )
                    print(
                        f"Fold {fold_number} | Epoch {epoch_number:03d}/{EPOCHS} | "
                        f"Train loss={avg_train_loss:.6f} | Val loss={avg_val_loss:.6f} | "
                        f"Val Dice (corrosion-only)={dice_text} | LR={current_lr:.3e} | "
                        f"BestLoss={is_best_loss} | patience={patience_counter}/{PATIENCE}"
                    )

                if patience_counter >= int(PATIENCE):
                    if self.is_main:
                        print(
                            f"Early stopping fold {fold_number} at epoch {epoch_number}; "
                            f"best-loss epoch={best_epoch_by_loss}, "
                            f"best validation loss={best_val_loss:.6f}."
                        )
                    break
        finally:
            if history_handle is not None:
                history_handle.close()

        dist.barrier()
        if not checkpoint_path.is_file():
            raise RuntimeError(
                f"Fold {fold_number}: no best-loss checkpoint was saved at {checkpoint_path}."
            )

        result = {
            "fold": fold_number,
            "n_train_images": train_dataset_count,
            "n_val_images": val_dataset_count,
            "n_test_images": len(test_meta),
            "epochs_run": epochs_run,
            "best_epoch_by_loss": best_epoch_by_loss,
            "best_val_loss": float(best_val_loss),
            "val_dice_at_best_loss": (
                float(best_val_dice_at_best_loss)
                if np.isfinite(best_val_dice_at_best_loss)
                else None
            ),
            "best_epoch_by_dice_observed": best_epoch_by_dice,
            "best_val_dice_observed": (
                float(best_val_dice_observed) if np.isfinite(best_val_dice_observed) else None
            ),
            "base_seed": self.base_seed,
            "fold_seed": fold_seed,
            "world_size": self.world_size,
            "per_gpu_batch_size": self.batch_size,
            "global_batch_size_nominal": self.batch_size * self.world_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "training_objective": "pixelwise_cross_entropy",
            "checkpoint_selection": "lowest_sample_weighted_validation_loss",
        }
        if self.is_main:
            print(f"Completed fold {fold_number}. Selected checkpoint: {checkpoint_path}")

        del model, optimizer, scheduler, train_loader, val_loader, train_sampler, val_subset
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result

    def run_cv(self, folds_to_run: list[int]) -> None:
        current_results: list[dict[str, Any]] = []
        for fold_number in folds_to_run:
            fold_data = next(
                item for item in self.cv_splits if int(item["fold"]) == fold_number - 1
            )
            current_results.append(self.train_fold(fold_data))

        if self.is_main:
            summary_path = self.output_dir / "training_summary.json"
            previous: dict[int, dict[str, Any]] = {}
            if summary_path.is_file():
                with summary_path.open("r", encoding="utf-8") as handle:
                    old_rows = json.load(handle)
                if isinstance(old_rows, list):
                    previous = {int(row["fold"]): row for row in old_rows if "fold" in row}
            previous.update({int(row["fold"]): row for row in current_results})
            merged = [previous[number] for number in range(1, 6) if number in previous]
            temp_summary = summary_path.with_suffix(".json.tmp")
            with temp_summary.open("w", encoding="utf-8") as handle:
                json.dump(merged, handle, indent=2, ensure_ascii=False)
            os.replace(temp_summary, summary_path)
            print(f"Training summary saved: {summary_path}")
            print(f"Completed folds in summary: {[row['fold'] for row in merged]}")


def worker(
    rank: int,
    world_size: int,
    backend: str,
    folds_to_run: list[int],
    seed: int,
    splits: list[dict[str, Any]],
    metadata: pd.DataFrame,
    output_dir: str,
    training_config: dict[str, Any],
) -> None:
    setup_ddp(rank, world_size, backend)
    try:
        trainer = SegFormerTrainer(
            rank=rank,
            world_size=world_size,
            backend=backend,
            base_seed=seed,
            splits=splits,
            metadata=metadata,
            output_dir=Path(output_dir),
            training_config=training_config,
        )
        trainer.run_cv(folds_to_run)
    finally:
        cleanup_ddp()


# ---------------------------------------------------------------------------
# Run configuration / CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    default_backend = "gloo" if os.name == "nt" else "nccl"
    parser = argparse.ArgumentParser(
        description="Train SegFormer with corrected five-fold DDP and validation-loss selection."
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        choices=range(1, 6),
        default=[1, 2, 3, 4, 5],
        help="CV folds to train (default: all five).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default=default_backend)
    parser.add_argument("--master-port", type=int, default=12355)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="New output directory. Defaults to SAVE_DIR/segformer_cv_corrected_loss.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of checkpoints/history for the requested folds only.",
    )
    return parser.parse_args()


def make_output_dir(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


def write_or_check_run_config(
    output_dir: Path,
    config: dict[str, Any],
    split_path: Path,
    metadata_path: Path,
    seed: int,
    backend: str,
) -> None:
    """Prevent accidentally mixing folds trained with different settings."""
    output_dir.mkdir(parents=True, exist_ok=True)
    run_config_path = output_dir / "run_config.json"
    payload = {
        "script": Path(__file__).name,
        "project_root": str(BASE_DIR),
        "cv_splits_path": str(split_path),
        "metadata_path": str(metadata_path),
        "base_seed": int(seed),
        "backend": backend,
        "training_config": config,
    }
    if run_config_path.is_file():
        with run_config_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != payload:
            raise RuntimeError(
                f"Existing run_config.json in {output_dir} does not match this run. "
                "Use a new --output-dir rather than mixing incompatible folds."
            )
    else:
        legacy_outputs = list(output_dir.glob("fold*_best.pth"))
        legacy_outputs += list(output_dir.glob("fold*_training_history.csv"))
        if (output_dir / "training_summary.json").exists() or legacy_outputs:
            raise RuntimeError(
                f"Output directory {output_dir} already contains fold results but no run_config.json. "
                "Choose a new --output-dir to avoid mixing results from an unknown protocol."
            )
        temp_path = run_config_path.with_suffix(".json.tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        os.replace(temp_path, run_config_path)


def main() -> None:
    args = parse_args()
    if len(args.folds) != len(set(args.folds)):
        raise ValueError("Duplicate fold numbers were supplied.")
    if args.world_size < 2:
        raise ValueError("DDP world_size must be at least 2.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this DDP training script.")
    if torch.cuda.device_count() < args.world_size:
        raise RuntimeError(
            f"Requested world_size={args.world_size}, but only "
            f"{torch.cuda.device_count()} CUDA device(s) are visible."
        )
    if args.backend == "nccl" and os.name == "nt":
        raise RuntimeError("NCCL is not available for native Windows PyTorch; use --backend gloo.")
    if not 1 <= args.master_port <= 65535:
        raise ValueError("--master-port must be between 1 and 65535.")

    training_config = get_training_config(args.world_size)
    splits, metadata, split_path, metadata_path = load_cv_data()
    split_summary = validate_cv_protocol(splits, metadata)
    output_dir = make_output_dir(args.output_dir)
    write_or_check_run_config(
        output_dir, training_config, split_path, metadata_path, args.seed, args.backend
    )

    # Refuse silent overwrites. Staged runs are supported by requesting only
    # folds whose checkpoints do not yet exist (e.g. --folds 2 3 4 5).
    candidate_outputs = []
    for fold in args.folds:
        candidate_outputs.extend(
            [
                output_dir / f"fold{fold}_best.pth",
                output_dir / f"fold{fold}_best.pth.tmp",
                output_dir / f"fold{fold}_training_history.csv",
            ]
        )
    existing_targets = [path for path in candidate_outputs if path.exists()]
    if existing_targets and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing fold checkpoint(s): "
            + ", ".join(str(path) for path in existing_targets)
            + ". Use --overwrite only if replacement is intentional, or select the remaining folds."
        )

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args.master_port)

    print("\nSegFormer five-fold CV preflight passed.")
    print(f"Project root: {BASE_DIR}")
    print(f"CV splits: {split_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Split audit: {json.dumps(split_summary, ensure_ascii=False)}")
    print(f"Training configuration: {json.dumps(training_config, ensure_ascii=False)}")
    print(f"Folds requested: {args.folds}")
    print(f"Output directory: {output_dir}")
    print(f"DDP: world_size={args.world_size}, backend={args.backend}, port={args.master_port}")

    mp.spawn(
        worker,
        args=(
            args.world_size,
            args.backend,
            args.folds,
            args.seed,
            splits,
            metadata,
            str(output_dir),
            training_config,
        ),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()
