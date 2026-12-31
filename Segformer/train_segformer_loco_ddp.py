"""Train SegFormer MiT-B0 on the four validated LOCO splits using DDP.

Paper 1 protocol
----------------
- RGB corrosion segmentation; two semantic classes (background / corrosion).
- Four LOCO folds: 1F, 2U, 3S and 4C are held out in turn.
- Each split contains all 526 images (506 corrosion-containing + 20 clean).
- Physical specimen allocation is 12 train / 3 validation / 5 test.
- Clean images remain in train/validation loss and are retained as test
  negative controls. They are excluded from foreground Dice monitoring.
- Test paths are audited but never loaded by the training or validation loop.
- Existing four-folder LOCO checkpoints are checked before a corrected rerun.
  Their model weights are strictly checked; hyperparameters are compared where
  they were serialized and explicitly reported as unverifiable when absent.
- CrossEntropyLoss + AdamW + CosineAnnealingLR.
- Best checkpoint and early stopping are based on sample-weighted validation
  CrossEntropyLoss over ALL validation images. Validation Dice is monitor-only
  and is macro-averaged over corrosion-containing validation images.
- DDP training sampler uses one shared seed on every rank and pads rather than
  drops samples. DataLoader drop_last=False retains each rank's final batch.
- Validation uses non-padding rank-strided shards; each validation image is
  evaluated exactly once. The unwrapped module is used for validation to avoid
  DDP forward collectives when ranks have unequal validation batch counts.
- SegFormer's BatchNorm buffers are broadcast from rank 0 immediately before
  validation. The rank-0 checkpoint therefore contains the same buffers used
  to calculate the global validation loss that selected it.

Output safety
-------------
The default output root is SAVE_DIR. Checkpoints use the established four-folder
layout, for example <SAVE_DIR>/segformer_loco_1F/best.pth. The old best.pth is
replaced atomically when a new best checkpoint is saved. Existing legacy
training_history.csv and training_summary.json files are preserved; new logs use
*_checked_final names. Existing target files are protected unless --overwrite
is explicit.

Example (native Windows, four GPUs):
    python train_segformer_loco_ddp_checked_final.py --coatings 1F 2U 3S 4C \
        --world-size 4 --backend gloo

Run from the project environment. Place this script in the project root or
inside a project subdirectory (for example, SegFormer/).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter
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
from transformers import SegformerConfig, SegformerForSemanticSegmentation


def _has_project_layout(path: Path) -> bool:
    has_shared_utils = (path / "shared_utils").is_dir()
    has_configs = (
        (path / "configs.py").is_file()
        or (path / "configs").is_dir()
        or (path / "configs").is_file()
    )
    return has_shared_utils and has_configs


def find_project_root() -> Path:
    """Find the project root containing shared_utils and the configs module."""
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if _has_project_layout(candidate):
            return candidate
    raise FileNotFoundError(
        "Could not locate the project root. Place this script in H:\\TAI\\Segmentation1 "
        "or one of its subdirectories, where shared_utils/ and configs.py (or "
        "configs/) are available."
    )


BASE_DIR = find_project_root()
sys.path.insert(0, str(BASE_DIR))

from configs import (  # noqa: E402
    BATCH_SIZE,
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


COATINGS = ("1F", "2U", "3S", "4C")
DATASET_DIR = BASE_DIR / "dataset"
SPLIT_DIR = DATASET_DIR / "loco_splits"
DEFAULT_OUTPUT_DIR = Path(SAVE_DIR)
RUN_CONFIG_FILENAME = "segformer_loco_checked_final_run_config.json"
EXPECTED_TOTAL_IMAGES = 526
EXPECTED_BACKGROUND_IMAGES = 20
EXPECTED_BASE_SPECIMENS = 20
EXPECTED_PARTS = ("train", "val", "test")
EXPECTED_IMAGE_COUNTS = {
    "1F": {"train": 320, "val": 79, "test": 127},
    "2U": {"train": 334, "val": 61, "test": 131},
    "3S": {"train": 311, "val": 79, "test": 136},
    "4C": {"train": 332, "val": 62, "test": 132},
}
EXPECTED_BASE_COUNTS = {"train": 12, "val": 3, "test": 5}
EXPECTED_BACKGROUND_COUNTS = {"train": 12, "val": 3, "test": 5}
BACKGROUND_SUFFIX_TO_LEVEL = {
    "A": "0.03",
    "B": "0.1",
    "C": "0.3",
    "D": "1",
    "E": "3",
}


# ---------------------------------------------------------------------------
# Project paths and input validation
# ---------------------------------------------------------------------------
def resolve_config_file(value: Any, label: str) -> Path:
    path = Path(str(value)).expanduser()
    candidates = [path] if path.is_absolute() else [Path.cwd() / path, BASE_DIR / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find {label} {value!r}. Checked: "
        + "; ".join(str(p) for p in candidates)
    )


def resolve_data_file(value: Any, label: str, cache: dict[str, str]) -> str:
    raw = str(value).strip()
    if not raw:
        raise ValueError(f"Empty path found for {label}.")
    if raw in cache:
        return cache[raw]
    path = Path(raw).expanduser()
    # CorrosionDataset resolves relative paths beneath BASE_DIR/dataset. Try
    # that location first, then project-root and current-working-directory
    # forms for compatibility with existing absolute/project-relative paths.
    candidates = (
        [path]
        if path.is_absolute()
        else [DATASET_DIR / path, BASE_DIR / path, Path.cwd() / path]
    )
    for candidate in candidates:
        if candidate.is_file():
            resolved = str(candidate.resolve())
            cache[raw] = resolved
            return resolved
    raise FileNotFoundError(
        f"Missing {label}: {raw!r}. Checked: " + "; ".join(str(p) for p in candidates)
    )


def basename(path_value: Any) -> str:
    return str(path_value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def get_base_id(specimen_id: str) -> str:
    """Map an image-level specimen_id to its physical specimen ID.

    This deliberately reuses the established clean-image suffix mapping from
    the existing LOCO split-generation/training code; no new mapping is inferred.
    """
    parts = str(specimen_id).strip().split("-")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse image-level specimen_id: {specimen_id!r}")

    coating, defect_level = parts[0], parts[1]
    if defect_level == "0":
        if len(parts) < 4:
            raise ValueError(f"Background specimen ID has no suffix: {specimen_id!r}")
        suffix = parts[3]
        if suffix not in BACKGROUND_SUFFIX_TO_LEVEL:
            raise ValueError(
                f"Unknown background suffix {suffix!r} in specimen_id {specimen_id!r}."
            )
        defect_level = BACKGROUND_SUFFIX_TO_LEVEL[suffix]
    return f"{coating}-{defect_level}"


def load_and_validate_metadata() -> tuple[pd.DataFrame, Path]:
    metadata_path = resolve_config_file(METADATA_PATH, "metadata CSV")
    metadata = pd.read_csv(metadata_path)
    required = {"specimen_id", "image_path", "mask_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing required columns: {sorted(missing)}")
    if len(metadata) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_IMAGES} metadata rows, found {len(metadata)}."
        )

    metadata = metadata.copy()
    for column in required:
        if metadata[column].isna().any():
            raise ValueError(f"metadata.csv contains missing values in {column!r}.")
        metadata[column] = metadata[column].astype(str).str.strip()
    if metadata["specimen_id"].duplicated().any():
        raise ValueError("metadata.csv contains duplicate image-level specimen_id values.")
    for column in ("image_path", "mask_path"):
        if metadata[column].map(basename).duplicated().any():
            raise ValueError(f"metadata.csv contains duplicate {column} basenames.")

    base_ids = {get_base_id(value) for value in metadata["specimen_id"].tolist()}
    if len(base_ids) != EXPECTED_BASE_SPECIMENS:
        raise ValueError(
            f"Expected {EXPECTED_BASE_SPECIMENS} physical specimens in metadata, "
            f"found {len(base_ids)}."
        )
    background_count = sum(
        1 for value in metadata["specimen_id"].tolist()
        if str(value).split("-")[1] == "0"
    )
    if background_count != EXPECTED_BACKGROUND_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_BACKGROUND_IMAGES} clean images in metadata, "
            f"found {background_count}."
        )
    return metadata, metadata_path


def validate_one_loco_split(
    coating: str,
    metadata_index: pd.DataFrame,
    path_cache: dict[str, str],
) -> dict[str, Any]:
    split_path = SPLIT_DIR / f"loco_{coating}.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"LOCO split JSON not found: {split_path}")

    with split_path.open("r", encoding="utf-8") as handle:
        split_json = json.load(handle)
    if not isinstance(split_json, list) or len(split_json) != 1:
        raise ValueError(
            f"{split_path.name}: expected a JSON list containing exactly one LOCO fold."
        )
    fold = split_json[0]
    if not isinstance(fold, dict):
        raise TypeError(f"{split_path.name}: the sole fold entry must be a JSON object.")

    all_ids: list[str] = []
    all_image_basenames: list[str] = []
    all_mask_basenames: list[str] = []
    base_sets: dict[str, set[str]] = {}
    clean_counts: dict[str, int] = {}
    image_counts: dict[str, int] = {}
    normalized_fold: dict[str, Any] = dict(fold)

    for part in EXPECTED_PARTS:
        section = fold.get(part)
        if not isinstance(section, dict):
            raise ValueError(f"{split_path.name}: missing or invalid {part!r} section.")
        for key in ("images", "masks", "specimens", "base_ids"):
            if key not in section or not isinstance(section[key], list):
                raise ValueError(f"{split_path.name}/{part}: missing/invalid {key!r} list.")

        images = [str(value).strip() for value in section["images"]]
        masks = [str(value).strip() for value in section["masks"]]
        specimen_ids = [str(value).strip() for value in section["specimens"]]
        base_id_values = [str(value).strip() for value in section["base_ids"]]
        declared_bases = set(base_id_values)

        if len(base_id_values) != len(declared_bases):
            raise ValueError(f"{split_path.name}/{part}: duplicate base_ids.")
        if not images or not (len(images) == len(masks) == len(specimen_ids)):
            raise ValueError(
                f"{split_path.name}/{part}: images/masks/specimens must be nonempty "
                "and have identical lengths."
            )
        if len(set(specimen_ids)) != len(specimen_ids):
            raise ValueError(f"{split_path.name}/{part}: duplicate image-level specimen IDs.")
        image_names = [basename(value) for value in images]
        mask_names = [basename(value) for value in masks]
        if len(set(image_names)) != len(image_names):
            raise ValueError(f"{split_path.name}/{part}: duplicate image paths/basenames.")
        if len(set(mask_names)) != len(mask_names):
            raise ValueError(f"{split_path.name}/{part}: duplicate mask paths/basenames.")

        derived_bases = {get_base_id(value) for value in specimen_ids}
        if derived_bases != declared_bases:
            raise ValueError(
                f"{split_path.name}/{part}: declared base_ids do not match specimen IDs. "
                f"Missing={sorted(derived_bases - declared_bases)}; "
                f"unexpected={sorted(declared_bases - derived_bases)}"
            )
        if len(derived_bases) != EXPECTED_BASE_COUNTS[part]:
            raise ValueError(
                f"{split_path.name}/{part}: expected {EXPECTED_BASE_COUNTS[part]} base "
                f"specimens, found {len(derived_bases)}."
            )

        clean_count = sum(1 for value in specimen_ids if value.split("-")[1] == "0")
        if clean_count != EXPECTED_BACKGROUND_COUNTS[part]:
            raise ValueError(
                f"{split_path.name}/{part}: expected {EXPECTED_BACKGROUND_COUNTS[part]} "
                f"clean images, found {clean_count}."
            )

        # Cross-check every JSON row against metadata.csv and resolve real files.
        resolved_images: list[str] = []
        resolved_masks: list[str] = []
        missing_ids = [value for value in specimen_ids if value not in metadata_index.index]
        if missing_ids:
            raise ValueError(
                f"{split_path.name}/{part}: specimen IDs absent from metadata.csv: "
                f"{missing_ids[:10]}"
            )
        for specimen_id, image_path, mask_path in zip(specimen_ids, images, masks):
            metadata_row = metadata_index.loc[specimen_id]
            if basename(image_path) != basename(metadata_row["image_path"]):
                raise ValueError(
                    f"{split_path.name}/{part}: image path mismatch for {specimen_id}: "
                    f"JSON={image_path!r}, metadata={metadata_row['image_path']!r}"
                )
            if basename(mask_path) != basename(metadata_row["mask_path"]):
                raise ValueError(
                    f"{split_path.name}/{part}: mask path mismatch for {specimen_id}: "
                    f"JSON={mask_path!r}, metadata={metadata_row['mask_path']!r}"
                )
            resolved_json_image = resolve_data_file(
                image_path, f"JSON image for {specimen_id}", path_cache
            )
            resolved_metadata_image = resolve_data_file(
                metadata_row["image_path"], f"metadata image for {specimen_id}", path_cache
            )
            if not os.path.samefile(resolved_json_image, resolved_metadata_image):
                raise ValueError(
                    f"{split_path.name}/{part}: JSON and metadata image paths resolve "
                    f"to different files for {specimen_id}: {resolved_json_image!r} vs "
                    f"{resolved_metadata_image!r}"
                )

            resolved_json_mask = resolve_data_file(
                mask_path, f"JSON mask for {specimen_id}", path_cache
            )
            resolved_metadata_mask = resolve_data_file(
                metadata_row["mask_path"], f"metadata mask for {specimen_id}", path_cache
            )
            if not os.path.samefile(resolved_json_mask, resolved_metadata_mask):
                raise ValueError(
                    f"{split_path.name}/{part}: JSON and metadata mask paths resolve "
                    f"to different files for {specimen_id}: {resolved_json_mask!r} vs "
                    f"{resolved_metadata_mask!r}"
                )

            resolved_images.append(resolved_json_image)
            resolved_masks.append(resolved_json_mask)

        normalized_section = dict(section)
        normalized_section["images"] = resolved_images
        normalized_section["masks"] = resolved_masks
        normalized_section["specimens"] = specimen_ids
        normalized_fold[part] = normalized_section

        base_sets[part] = derived_bases
        clean_counts[part] = clean_count
        image_counts[part] = len(images)
        all_ids.extend(specimen_ids)
        all_image_basenames.extend(image_names)
        all_mask_basenames.extend(mask_names)

    if image_counts != EXPECTED_IMAGE_COUNTS[coating]:
        raise ValueError(
            f"{split_path.name}: image counts differ from the verified LOCO split. "
            f"Expected={EXPECTED_IMAGE_COUNTS[coating]}, found={image_counts}. "
            "Re-audit the split JSON before training if the split was intentionally changed."
        )
    if sum(image_counts.values()) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: expected 526 total images, got {sum(image_counts.values())}.")
    if len(all_ids) != EXPECTED_TOTAL_IMAGES or len(set(all_ids)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: image-level specimen IDs are not a 526-row partition.")
    if len(set(all_image_basenames)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: image filenames are not unique across all partitions.")
    if len(set(all_mask_basenames)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: mask filenames are not unique across all partitions.")

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        image_id_overlap = set(fold[left]["specimens"]) & set(fold[right]["specimens"])
        base_overlap = base_sets[left] & base_sets[right]
        if image_id_overlap or base_overlap:
            raise ValueError(
                f"{split_path.name}: data leakage between {left} and {right}. "
                f"Image overlap={sorted(image_id_overlap)[:5]}, "
                f"base overlap={sorted(base_overlap)}"
            )

    # Exact 12/3/5 specimen allocation by visible coating, and all five held-out
    # physical specimens must belong to the selected test coating.
    visible_coatings = set(COATINGS) - {coating}
    train_per_coating = Counter(base.split("-", 1)[0] for base in base_sets["train"])
    val_per_coating = Counter(base.split("-", 1)[0] for base in base_sets["val"])
    if train_per_coating != Counter({name: 4 for name in visible_coatings}):
        raise ValueError(
            f"{split_path.name}: expected four training specimens per visible coating, "
            f"found {dict(train_per_coating)}."
        )
    if val_per_coating != Counter({name: 1 for name in visible_coatings}):
        raise ValueError(
            f"{split_path.name}: expected one validation specimen per visible coating, "
            f"found {dict(val_per_coating)}."
        )
    test_coatings = {base.split("-", 1)[0] for base in base_sets["test"]}
    if test_coatings != {coating} or len(base_sets["test"]) != 5:
        raise ValueError(
            f"{split_path.name}: test must contain exactly five physical specimens "
            f"from held-out coating {coating}; found {sorted(base_sets['test'])}."
        )
    for part in ("train", "val"):
        if any(base.split("-", 1)[0] == coating for base in base_sets[part]):
            raise ValueError(f"{split_path.name}: held-out coating {coating} leaked into {part}.")

    return {
        "coating": coating,
        "split_path": str(split_path.resolve()),
        "fold": normalized_fold,
        "image_counts": image_counts,
        "base_counts": {part: len(base_sets[part]) for part in EXPECTED_PARTS},
        "clean_counts": clean_counts,
        "test_image_ids": [str(value).strip() for value in fold["test"]["specimens"]],
        "test_base_ids": sorted(base_sets["test"]),
        "all_specimen_ids": all_ids,
    }


def load_and_validate_all_loco_splits() -> tuple[dict[str, dict[str, Any]], pd.DataFrame, Path, dict[str, Any]]:
    metadata, metadata_path = load_and_validate_metadata()
    metadata_index = metadata.set_index("specimen_id", drop=False)
    path_cache: dict[str, str] = {}

    validated: dict[str, dict[str, Any]] = {}
    for coating in COATINGS:
        validated[coating] = validate_one_loco_split(coating, metadata_index, path_cache)

    # Across the four held-out folds, every one of the 526 images and 20
    # physical specimens must appear in exactly one test set.
    all_test_ids: list[str] = []
    all_test_base_ids: list[str] = []
    for coating in COATINGS:
        all_test_ids.extend(validated[coating]["test_image_ids"])
        all_test_base_ids.extend(validated[coating]["test_base_ids"])
    metadata_ids = set(metadata["specimen_id"].tolist())
    metadata_bases = {get_base_id(value) for value in metadata_ids}
    if len(all_test_ids) != EXPECTED_TOTAL_IMAGES or set(all_test_ids) != metadata_ids:
        raise ValueError(
            "The four LOCO test sets must cover all 526 metadata image IDs exactly once. "
            f"Rows={len(all_test_ids)}, unique={len(set(all_test_ids))}, "
            f"missing={len(metadata_ids - set(all_test_ids))}, "
            f"unexpected={len(set(all_test_ids) - metadata_ids)}."
        )
    # Each image-level ID maps to one physical specimen, so count unique base
    # IDs (five per held-out coating), not all 526 image-to-base mappings.
    if (
        len(all_test_base_ids) != EXPECTED_BASE_SPECIMENS
        or len(set(all_test_base_ids)) != EXPECTED_BASE_SPECIMENS
        or set(all_test_base_ids) != metadata_bases
    ):
        raise ValueError(
            "The four LOCO test sets must cover all 20 physical specimens exactly once. "
            f"Rows={len(all_test_base_ids)}, unique={len(set(all_test_base_ids))}, "
            f"expected={len(metadata_bases)}."
        )

    split_summary = {
        coating: {
            "images": validated[coating]["image_counts"],
            "base_specimens": validated[coating]["base_counts"],
            "clean_images": validated[coating]["clean_counts"],
        }
        for coating in COATINGS
    }
    return validated, metadata, metadata_path, split_summary


# ---------------------------------------------------------------------------
# Configuration and DDP helpers
# ---------------------------------------------------------------------------
def get_training_config(world_size: int) -> dict[str, Any]:
    if "segformer" not in MODEL_CONFIGS or not isinstance(MODEL_CONFIGS["segformer"], dict):
        raise KeyError("configs.MODEL_CONFIGS must contain a dictionary at key 'segformer'.")
    if "mask2former" not in MODEL_CONFIGS or not isinstance(MODEL_CONFIGS["mask2former"], dict):
        raise KeyError(
            "configs.MODEL_CONFIGS must contain a dictionary at key 'mask2former' "
            "to verify matched SegFormer/Mask2Former training hyperparameters."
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
            "SegFormer/Mask2Former hyperparameters are not matched: " + details
            + ". Check configs.MODEL_CONFIGS before training."
        )

    if seg_values["batch_size_per_gpu"] < 1:
        raise ValueError("Per-GPU batch size must be >= 1.")
    if (
        not np.isfinite(seg_values["learning_rate"])
        or not np.isfinite(seg_values["weight_decay"])
        or seg_values["learning_rate"] <= 0
        or seg_values["weight_decay"] < 0
    ):
        raise ValueError("Invalid or non-finite SegFormer learning_rate/weight_decay.")
    if int(EPOCHS) < 1 or int(PATIENCE) < 1 or int(NUM_WORKERS) < 0:
        raise ValueError("EPOCHS/PATIENCE must be >= 1 and NUM_WORKERS must be >= 0.")
    model_name = str(seg_cfg.get("model_name", "nvidia/mit-b0")).strip()
    if not model_name:
        raise ValueError("MODEL_CONFIGS['segformer']['model_name'] must be non-empty.")

    return {
        "model_name": model_name,
        **seg_values,
        "epochs": int(EPOCHS),
        "early_stopping_patience": int(PATIENCE),
        "num_workers": int(NUM_WORKERS),
        "world_size": int(world_size),
        "nominal_global_batch_size": seg_values["batch_size_per_gpu"] * int(world_size),
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "loss": "CrossEntropyLoss",
        "checkpoint_selection": "lowest_sample_weighted_validation_loss_all_images",
        "early_stopping_metric": "sample_weighted_validation_loss_all_images",
        "validation_dice": "macro_per_image_corrosion_images_only_monitor",
        "sampler_seed": "shared_across_ranks",
        "train_sampler_drop_last": False,
        "train_dataloader_drop_last": False,
        "validation_sampler": "non_padding_rank_strided_shards",
        "validation_batchnorm_buffers": "broadcast_from_rank0_before_validation",
    }


def set_seed(base_seed: int, rank: int) -> int:
    process_seed = int(base_seed) + int(rank)
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    torch.cuda.manual_seed_all(process_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return process_seed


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
    """Initialize the selected CUDA device safely for the requested backend.

    The Windows/Gloo path follows the project's known-working order (initialize
    the process group, then select the device). NCCL selects the CUDA device
    first so communicator initialization cannot bind to the wrong GPU.
    """
    if backend == "nccl":
        torch.cuda.set_device(rank)
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    elif backend == "gloo":
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        torch.cuda.set_device(rank)
    else:
        raise ValueError(f"Unsupported DDP backend: {backend}")


def cleanup_ddp() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def reduce_sum_count(
    local_sum: float,
    local_count: int,
    device: torch.device,
    backend: str,
) -> tuple[float, int]:
    """All-reduce a sum/count pair; every rank must call it in identical order."""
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
    """Broadcast all buffers from rank 0 before uneven-shard, unwrapped validation.

    This includes SegFormer's BatchNorm running_mean, running_var and
    num_batches_tracked buffers. Gloo on Windows broadcasts CPU copies because
    Gloo does not broadcast CUDA-resident model buffers directly.
    """
    for buffer in module.buffers():
        if backend == "nccl":
            dist.broadcast(buffer, src=0)
        elif backend == "gloo":
            cpu_buffer = buffer.detach().cpu().contiguous()
            dist.broadcast(cpu_buffer, src=0)
            buffer.copy_(cpu_buffer.to(device=buffer.device, dtype=buffer.dtype))
        else:
            raise ValueError(f"Unsupported DDP backend for buffer synchronization: {backend}")


def normalize_mask_batch(masks: torch.Tensor, device: torch.device) -> torch.Tensor:
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3:
        raise ValueError(
            "Expected masks with shape (B,H,W) or (B,1,H,W), "
            f"received {tuple(masks.shape)}."
        )
    masks = masks.to(device=device, dtype=torch.long, non_blocking=True)
    if masks.numel() > 0:
        min_value = int(masks.min().item())
        max_value = int(masks.max().item())
        if min_value < 0 or max_value > 1:
            raise ValueError(
                "SegFormer expects binary class-index masks with values 0/1; "
                f"observed [{min_value}, {max_value}]. Check CorrosionDataset/transforms."
            )
    return masks


# ---------------------------------------------------------------------------
# LOCO trainer
# ---------------------------------------------------------------------------
def train_one_coating(
    rank: int,
    world_size: int,
    backend: str,
    coating: str,
    validated_split: dict[str, Any],
    seed: int,
    output_dir: Path,
    training_config: dict[str, Any],
) -> dict[str, Any]:
    is_main = rank == 0
    device = torch.device(f"cuda:{rank}")
    process_seed = set_seed(seed, rank)
    fold = validated_split["fold"]
    train_section = fold["train"]
    val_section = fold["val"]

    train_dataset = CorrosionDataset(
        train_section["images"],
        train_section["masks"],
        transform=get_train_transform(),
    )
    val_dataset = CorrosionDataset(
        val_section["images"],
        val_section["masks"],
        transform=get_val_transform(),
    )

    # Same seed on every rank: DistributedSampler constructs one global
    # permutation and partitions it into rank-specific shards.
    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=int(seed),
        drop_last=False,
    )
    val_indices = list(range(rank, len(val_dataset), world_size))
    val_subset = Subset(val_dataset, val_indices)

    train_generator = torch.Generator().manual_seed(int(seed) + rank)
    val_generator = torch.Generator().manual_seed(int(seed) + 10_000 + rank)
    batch_size = int(training_config["batch_size_per_gpu"])
    num_workers = int(training_config["num_workers"])

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=worker_init_fn,
        generator=train_generator,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=worker_init_fn,
        generator=val_generator,
        persistent_workers=False,
    )
    if len(train_loader) == 0 or len(val_loader) == 0:
        raise RuntimeError(
            f"{coating}: empty train/validation loader on rank {rank}. "
            f"train={len(train_dataset)}, val shard={len(val_subset)}."
        )

    train_dataset_count = len(train_dataset)
    val_dataset_count = len(val_dataset)
    train_padding = train_sampler.total_size - train_dataset_count

    directory_error: str | None = None
    if is_main:
        try:
            fold_output_dir = output_dir / f"segformer_loco_{coating}"
            fold_output_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            directory_error = f"{type(exc).__name__}: {exc}"
    directory_status = [directory_error]
    dist.broadcast_object_list(directory_status, src=0)
    if directory_status[0] is not None:
        raise RuntimeError(f"{coating}: cannot create output directory: {directory_status[0]}")

    if is_main:
        print("\n" + "=" * 76)
        print(f"SegFormer MiT-B0 | LOCO held-out coating: {coating}")
        print("=" * 76)
        print(f"Images train/val/test: {validated_split['image_counts']}")
        print(f"Base specimens train/val/test: {validated_split['base_counts']}")
        print(f"Clean images train/val/test: {validated_split['clean_counts']}")
        print(
            f"Train sampler: {train_dataset_count} original images, {train_padding} "
            f"padding occurrence(s), {train_sampler.num_samples} samples/rank; "
            "DataLoader drop_last=False"
        )
        print(
            f"Validation: {val_dataset_count} images, exactly-once rank-strided shards; "
            f"rank {rank} receives {len(val_subset)}"
        )
        print(
            f"Batch/GPU={batch_size}; nominal global batch="
            f"{batch_size * world_size}; LR={training_config['learning_rate']:g}; "
            f"WD={training_config['weight_decay']:g}; seed={seed}"
        )
        print(
            f"DDP backend={backend}; world_size={world_size}; device={device}; "
            f"process RNG seed(rank0)={seed}"
        )
        print(
            "Checkpoint selection: lowest sample-weighted validation CE across all "
            "validation images; early stopping on the same loss; Dice is monitor-only."
        )
        print("BatchNorm buffers: synchronized from rank 0 immediately before validation.")

    model_name = str(training_config["model_name"])
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_name,
        num_labels=2,
        ignore_mismatched_sizes=True,
    )
    if int(model.config.num_labels) != 2:
        raise RuntimeError(
            f"Expected a two-class SegFormer, got num_labels={model.config.num_labels}."
        )
    model = model.to(device)
    model = DDP(
        model,
        device_ids=[rank],
        output_device=rank,
        broadcast_buffers=True,
        find_unused_parameters=False,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(training_config["epochs"]),
    )

    fold_output_dir = output_dir / f"segformer_loco_{coating}"
    checkpoint_path = fold_output_dir / "best.pth"
    history_path = fold_output_dir / "training_history_checked_final.csv"
    summary_path = fold_output_dir / "training_summary_checked_final.json"
    history_fields = [
        "epoch",
        "train_loss",
        "train_samples_including_sampler_padding",
        "val_loss_all_images",
        "val_images_evaluated",
        "val_dice_corrosion_only",
        "val_corrosion_image_count",
        "learning_rate",
        "is_best_loss",
        "patience_counter",
    ]

    best_val_loss = float("inf")
    best_val_dice_at_best_loss = float("nan")
    best_val_dice_observed = float("nan")
    best_epoch_by_loss = 0
    best_epoch_by_dice = 0
    patience_counter = 0
    epochs_run = 0
    history_handle = None
    history_writer = None

    history_open_error: str | None = None
    if is_main:
        try:
            history_handle = history_path.open("w", newline="", encoding="utf-8")
            history_writer = csv.DictWriter(history_handle, fieldnames=history_fields)
            history_writer.writeheader()
            history_handle.flush()
        except Exception as exc:
            history_open_error = f"{type(exc).__name__}: {exc}"
    history_open_status = [history_open_error]
    dist.broadcast_object_list(history_open_status, src=0)
    if history_open_status[0] is not None:
        raise RuntimeError(f"{coating}: cannot initialize training history: {history_open_status[0]}")

    try:
        for epoch_index in range(int(training_config["epochs"])):
            epoch_number = epoch_index + 1
            epochs_run = epoch_number
            # Match the 0-based DistributedSampler epoch convention used by
            # SegFormer CV and the Mask2Former LOCO trainer. This keeps the
            # shared-seed shuffle schedule aligned across these experiments.
            train_sampler.set_epoch(epoch_index)
            model.train()
            local_train_sum = 0.0
            local_train_count = 0

            train_iterator = tqdm(
                train_loader,
                desc=f"{coating} | epoch {epoch_number}/{training_config['epochs']}",
                disable=not is_main,
                leave=False,
            )
            for images, masks in train_iterator:
                images = images.to(device, non_blocking=True)
                masks = normalize_mask_batch(masks, device)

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
                        f"Non-finite training loss: coating={coating}, epoch={epoch_number}."
                    )
                loss.backward()
                optimizer.step()

                batch_count = int(images.shape[0])
                local_train_sum += float(loss.detach().item()) * batch_count
                local_train_count += batch_count

            avg_train_loss, global_train_count = reduce_sum_count(
                local_train_sum, local_train_count, device, backend
            )
            if global_train_count != train_sampler.total_size:
                raise RuntimeError(
                    f"{coating}/epoch {epoch_number}: expected {train_sampler.total_size} "
                    f"training sample occurrences after sampler padding, observed "
                    f"{global_train_count}."
                )
            if not np.isfinite(avg_train_loss):
                raise RuntimeError(f"{coating}: non-finite aggregated training loss.")

            # SegFormer has BatchNorm buffers. DDP broadcasts buffers at the
            # start of each wrapped training forward, but each rank then updates
            # its local running statistics using its own batch. Before using the
            # unwrapped module on uneven validation shards, make every rank use
            # rank 0's exact buffers (the buffers that will be saved).
            model.eval()
            synchronize_model_buffers(model.module, backend)

            local_val_loss_sum = 0.0
            local_val_count = 0
            local_val_dice_sum = 0.0
            local_val_dice_count = 0
            with torch.no_grad():
                for images, masks in val_loader:
                    images = images.to(device, non_blocking=True)
                    masks = normalize_mask_batch(masks, device)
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
                            f"Non-finite validation loss: coating={coating}, epoch={epoch_number}."
                        )

                    batch_count = int(images.shape[0])
                    local_val_loss_sum += float(val_loss.item()) * batch_count
                    local_val_count += batch_count

                    predictions = logits.argmax(dim=1)
                    for prediction, target in zip(predictions, masks):
                        # Clean controls stay in CE loss but not foreground Dice.
                        if int((target == 1).sum().item()) == 0:
                            continue
                        true_positive = int(((prediction == 1) & (target == 1)).sum().item())
                        false_positive = int(((prediction == 1) & (target == 0)).sum().item())
                        false_negative = int(((prediction == 0) & (target == 1)).sum().item())
                        image_dice = 2.0 * true_positive / (
                            2.0 * true_positive + false_positive + false_negative + 1e-7
                        )
                        local_val_dice_sum += float(image_dice)
                        local_val_dice_count += 1

            # All ranks execute the same collective sequence despite different
            # numbers of validation batches/images per rank.
            avg_val_loss, global_val_count = reduce_sum_count(
                local_val_loss_sum, local_val_count, device, backend
            )
            avg_val_dice, global_val_dice_count = reduce_sum_count(
                local_val_dice_sum, local_val_dice_count, device, backend
            )
            if global_val_count != val_dataset_count:
                raise RuntimeError(
                    f"{coating}/epoch {epoch_number}: validation evaluated "
                    f"{global_val_count} images, expected exactly {val_dataset_count}."
                )
            if global_val_dice_count <= 0:
                raise RuntimeError(
                    f"{coating}/epoch {epoch_number}: no corrosion-containing validation "
                    "images were found; cannot monitor validation Dice."
                )
            if not np.isfinite(avg_val_loss) or not np.isfinite(avg_val_dice):
                raise RuntimeError(f"{coating}/epoch {epoch_number}: non-finite validation metric.")

            scheduler.step()
            current_lr = float(optimizer.param_groups[0]["lr"])
            is_best_loss = avg_val_loss < best_val_loss
            if is_best_loss:
                best_val_loss = float(avg_val_loss)
                best_val_dice_at_best_loss = float(avg_val_dice)
                best_epoch_by_loss = epoch_number
                patience_counter = 0
            else:
                patience_counter += 1

            if avg_val_dice > best_val_dice_observed:
                best_val_dice_observed = float(avg_val_dice)
                best_epoch_by_dice = epoch_number

            if is_best_loss:
                save_error: str | None = None
                if is_main:
                    try:
                        checkpoint = {
                            # Keep the "model" key for compatibility with the
                            # project's existing SegFormer evaluators.
                            "model": model.module.state_dict(),
                            "model_name": model_name,
                            "training_objective": "pixelwise_cross_entropy",
                            "num_labels": 2,
                            "held_out_coating": coating,
                            "epoch": epoch_number,
                            "best_epoch_by_loss": best_epoch_by_loss,
                            "best_val_loss": float(best_val_loss),
                            "val_dice": float(avg_val_dice),
                            "val_dice_at_best_loss": float(best_val_dice_at_best_loss),
                            "best_val_dice_observed": float(best_val_dice_observed),
                            "best_epoch_by_dice_observed": best_epoch_by_dice,
                            "checkpoint_selection": "lowest_sample_weighted_validation_loss_all_images",
                            "early_stopping_metric": "sample_weighted_validation_loss_all_images",
                            "seed": int(seed),
                            "base_seed": int(seed),
                            "fold_seed": int(seed),
                            "process_seed_rank0": int(seed),
                            "sampler_seed": int(seed),
                            "world_size": int(world_size),
                            "per_gpu_batch_size": batch_size,
                            "global_batch_size_nominal": batch_size * world_size,
                            "learning_rate": float(training_config["learning_rate"]),
                            "weight_decay": float(training_config["weight_decay"]),
                            "epochs_configured": int(training_config["epochs"]),
                            "patience_configured": int(training_config["early_stopping_patience"]),
                            "train_dataloader_drop_last": False,
                            "train_sampler_padding_occurrences": int(train_padding),
                            "validation_sampler": "non_padding_rank_strided_shards",
                            "validation_images_evaluated_once": True,
                            "validation_batchnorm_buffers_synced_from_rank0": True,
                            "clean_images_in_training_and_validation_loss": True,
                            "foreground_dice_excludes_clean_images": True,
                            "image_counts": validated_split["image_counts"],
                            "base_specimen_counts": validated_split["base_counts"],
                            "clean_image_counts": validated_split["clean_counts"],
                        }
                        temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
                        torch.save(checkpoint, temporary_path)
                        os.replace(temporary_path, checkpoint_path)
                    except Exception as exc:  # propagate rank-0 save errors to all ranks
                        save_error = f"{type(exc).__name__}: {exc}"
                status = [save_error]
                dist.broadcast_object_list(status, src=0)
                if status[0] is not None:
                    raise RuntimeError(f"{coating}: rank-0 checkpoint save failed: {status[0]}")

            log_error: str | None = None
            if is_main:
                try:
                    row = {
                        "epoch": epoch_number,
                        "train_loss": float(avg_train_loss),
                        "train_samples_including_sampler_padding": global_train_count,
                        "val_loss_all_images": float(avg_val_loss),
                        "val_images_evaluated": global_val_count,
                        "val_dice_corrosion_only": float(avg_val_dice),
                        "val_corrosion_image_count": global_val_dice_count,
                        "learning_rate": current_lr,
                        "is_best_loss": int(is_best_loss),
                        "patience_counter": patience_counter,
                    }
                    history_writer.writerow(row)
                    history_handle.flush()
                    print(
                        f"{coating} | Epoch {epoch_number:03d}/{training_config['epochs']} | "
                        f"Train loss={avg_train_loss:.6f} | Val loss={avg_val_loss:.6f} | "
                        f"Val Dice(corrosion only)={avg_val_dice * 100.0:.2f}% | "
                        f"LR={current_lr:.3e} | best_loss={is_best_loss} | "
                        f"patience={patience_counter}/{training_config['early_stopping_patience']}"
                    )
                except Exception as exc:
                    log_error = f"{type(exc).__name__}: {exc}"
            log_status = [log_error]
            dist.broadcast_object_list(log_status, src=0)
            if log_status[0] is not None:
                raise RuntimeError(f"{coating}: rank-0 training-history write failed: {log_status[0]}")

            if patience_counter >= int(training_config["early_stopping_patience"]):
                if is_main:
                    print(
                        f"Early stopping {coating} at epoch {epoch_number}; "
                        f"best-loss epoch={best_epoch_by_loss}, "
                        f"best validation loss={best_val_loss:.6f}."
                    )
                break
    finally:
        if history_handle is not None:
            history_handle.close()

    dist.barrier()
    if not checkpoint_path.is_file():
        raise RuntimeError(f"{coating}: no best checkpoint was saved at {checkpoint_path}.")

    result = {
        "held_out_coating": coating,
        "n_train_images": train_dataset_count,
        "n_validation_images": val_dataset_count,
        "n_test_images": int(validated_split["image_counts"]["test"]),
        "n_clean_train_images": int(validated_split["clean_counts"]["train"]),
        "n_clean_validation_images": int(validated_split["clean_counts"]["val"]),
        "n_clean_test_images": int(validated_split["clean_counts"]["test"]),
        "epochs_run": epochs_run,
        "best_epoch_by_loss": best_epoch_by_loss,
        "best_validation_loss": float(best_val_loss),
        "validation_dice_at_best_loss_corrosion_only": float(best_val_dice_at_best_loss),
        "best_validation_dice_observed_corrosion_only": float(best_val_dice_observed),
        "best_epoch_by_dice_observed": best_epoch_by_dice,
        "seed": int(seed),
        "process_seed_rank0": int(seed),
        "world_size": int(world_size),
        "per_gpu_batch_size": batch_size,
        "nominal_global_batch_size": batch_size * world_size,
        "learning_rate": float(training_config["learning_rate"]),
        "weight_decay": float(training_config["weight_decay"]),
        "checkpoint_selection": "lowest_sample_weighted_validation_loss_all_images",
        "checkpoint_path": str(checkpoint_path),
        "training_history_path": str(history_path),
        "train_sampler_padding_occurrences": int(train_padding),
        "validation_batchnorm_buffers_synced_from_rank0": True,
    }
    summary_error: str | None = None
    if is_main:
        try:
            temporary_summary = summary_path.with_suffix(".json.tmp")
            with temporary_summary.open("w", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2, ensure_ascii=False)
            os.replace(temporary_summary, summary_path)
            print(f"Finished {coating}. Best checkpoint: {checkpoint_path}")
            print(f"Training summary: {summary_path}")
        except Exception as exc:
            summary_error = f"{type(exc).__name__}: {exc}"
    summary_status = [summary_error]
    dist.broadcast_object_list(summary_status, src=0)
    if summary_status[0] is not None:
        raise RuntimeError(f"{coating}: rank-0 summary write failed: {summary_status[0]}")

    del model, optimizer, scheduler, train_loader, val_loader, train_sampler, val_subset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def ddp_worker(
    rank: int,
    world_size: int,
    coatings: list[str],
    seed: int,
    backend: str,
    validated_splits: dict[str, dict[str, Any]],
    output_dir: str,
    training_config: dict[str, Any],
) -> None:
    setup_ddp(rank, world_size, backend)
    try:
        for coating in coatings:
            train_one_coating(
                rank=rank,
                world_size=world_size,
                backend=backend,
                coating=coating,
                validated_split=validated_splits[coating],
                seed=seed,
                output_dir=Path(output_dir),
                training_config=training_config,
            )
    finally:
        cleanup_ddp()


# ---------------------------------------------------------------------------
# Run configuration and command-line interface
# ---------------------------------------------------------------------------
def make_output_dir(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


def write_or_check_run_config(
    output_dir: Path,
    training_config: dict[str, Any],
    metadata_path: Path,
    validated_splits: dict[str, dict[str, Any]],
    seed: int,
    world_size: int,
    backend: str,
    overwrite: bool = False,
) -> None:
    """Write a project-specific run manifest without treating SAVE_DIR as empty.

    Checkpoints remain in the established four-folder layout:
        <output_dir>/segformer_loco_<coating>/best.pth
    The uniquely named manifest avoids colliding with unrelated files already
    present in SAVE_DIR.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / RUN_CONFIG_FILENAME
    payload = {
        "script": Path(__file__).name,
        "project_root": str(BASE_DIR),
        "output_directory": str(output_dir.resolve()),
        "checkpoint_layout": "segformer_loco_<coating>/best.pth",
        "metadata_path": str(metadata_path),
        "split_directory": str(SPLIT_DIR.resolve()),
        "loco_split_paths": {
            coating: validated_splits[coating]["split_path"] for coating in COATINGS
        },
        "split_audit": {
            coating: {
                "image_counts": validated_splits[coating]["image_counts"],
                "base_counts": validated_splits[coating]["base_counts"],
                "clean_counts": validated_splits[coating]["clean_counts"],
            }
            for coating in COATINGS
        },
        "seed": int(seed),
        "world_size": int(world_size),
        "backend": backend,
        "training_config": training_config,
    }

    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing == payload:
            print(f"Existing run manifest verified: {config_path}")
            return
        if not overwrite:
            raise RuntimeError(
                f"{config_path} belongs to a different training configuration. "
                "Use --overwrite only after confirming that replacing this manifest "
                "and the selected coating outputs is intentional."
            )

    temporary_path = config_path.with_suffix(config_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    os.replace(temporary_path, config_path)
    print(f"Run manifest saved: {config_path}")

def validate_reference_checkpoints(
    coatings: list[str],
    training_config: dict[str, Any],
    seed: int,
    world_size: int,
) -> dict[str, str]:
    """Audit existing four-folder checkpoints before the corrected rerun.

    Older LOCO checkpoints contain only the model state, epoch, validation loss,
    validation Dice and held-out coating. Their training hyperparameters were not
    serialized, so those values cannot be retrospectively verified. For such
    checkpoints, this function verifies the held-out coating and performs a strict
    state-dict load into the currently configured two-class SegFormer architecture.
    Modern checkpoints are checked against every metadata field they record.
    """
    reference_root = make_output_dir(SAVE_DIR)
    model_name = str(training_config["model_name"])
    expected_common = {
        "model_name": model_name,
        "per_gpu_batch_size": int(training_config["batch_size_per_gpu"]),
        "learning_rate": float(training_config["learning_rate"]),
        "weight_decay": float(training_config["weight_decay"]),
        "seed": int(seed),
        "world_size": int(world_size),
        "epochs_configured": int(training_config["epochs"]),
        "patience_configured": int(training_config["early_stopping_patience"]),
    }

    # Instantiate the architecture once for strict compatibility checks of old
    # checkpoints. This does not load pretrained weights or use a GPU.
    try:
        seg_config = SegformerConfig.from_pretrained(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot load SegFormer configuration {model_name!r} to validate the "
            "existing checkpoints. Ensure the model config is cached or reachable."
        ) from exc
    seg_config.num_labels = 2
    seg_config.id2label = {0: "background", 1: "corrosion"}
    seg_config.label2id = {"background": 0, "corrosion": 1}
    architecture = SegformerForSemanticSegmentation(seg_config)

    status: dict[str, str] = {}
    unverifiable_by_coating: dict[str, list[str]] = {}
    for coating in coatings:
        checkpoint_path = reference_root / f"segformer_loco_{coating}" / "best.pth"
        if not checkpoint_path.is_file():
            status[coating] = f"reference checkpoint not found: {checkpoint_path}"
            print(f"Reference comparison ({coating}): SKIPPED — {status[coating]}")
            continue

        try:
            try:
                checkpoint = torch.load(
                    checkpoint_path, map_location="cpu", weights_only=False
                )
            except TypeError:
                checkpoint = torch.load(checkpoint_path, map_location="cpu")
        except Exception as exc:
            raise RuntimeError(
                f"Cannot read reference SegFormer LOCO checkpoint {checkpoint_path}: {exc}"
            ) from exc

        if not isinstance(checkpoint, dict):
            raise RuntimeError(
                f"Reference checkpoint for {coating} is not a dictionary: {checkpoint_path}"
            )
        state_dict = checkpoint.get("model")
        if not isinstance(state_dict, dict) or not state_dict:
            raise RuntimeError(
                f"Reference checkpoint for {coating} has no non-empty model state_dict: "
                f"{checkpoint_path}"
            )
        if str(checkpoint.get("held_out_coating", "")) != coating:
            raise RuntimeError(
                f"Checkpoint held_out_coating mismatch for {coating}: "
                f"found {checkpoint.get('held_out_coating')!r}."
            )

        # All checkpoints must be loadable into the exact current architecture.
        try:
            architecture.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise RuntimeError(
                f"Existing checkpoint for {coating} is not strictly compatible with "
                f"the configured two-class SegFormer {model_name!r}: {exc}"
            ) from exc

        has_objective = "training_objective" in checkpoint
        has_selection = "checkpoint_selection" in checkpoint
        if has_objective != has_selection:
            raise RuntimeError(
                f"Checkpoint for {coating} has incomplete protocol metadata: "
                "training_objective and checkpoint_selection must either both be present "
                "or both be absent."
            )

        if not has_objective:
            required_legacy = ("epoch", "best_val_loss", "val_dice")
            missing_legacy = [key for key in required_legacy if key not in checkpoint]
            if missing_legacy:
                raise RuntimeError(
                    f"Legacy checkpoint for {coating} lacks expected fields: {missing_legacy}."
                )
            try:
                legacy_epoch = int(checkpoint["epoch"])
                legacy_val_loss = float(checkpoint["best_val_loss"])
                legacy_val_dice = float(checkpoint["val_dice"])
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Legacy checkpoint for {coating} has invalid epoch/loss/Dice metadata."
                ) from exc
            if legacy_epoch < 1 or not np.isfinite(legacy_val_loss) or not np.isfinite(legacy_val_dice):
                raise RuntimeError(
                    f"Legacy checkpoint for {coating} has non-valid epoch/loss/Dice values."
                )

            # Compare any hyperparameter metadata that happens to be present, but
            # do not pretend absent legacy values can be verified.
            present_differences = {
                key: (checkpoint[key], expected)
                for key, expected in expected_common.items()
                if key in checkpoint and checkpoint[key] != expected
            }
            if present_differences:
                details = "; ".join(
                    f"{key}: existing={old!r}, current={new!r}"
                    for key, (old, new) in present_differences.items()
                )
                raise RuntimeError(
                    f"Legacy checkpoint metadata differs from the current configuration "
                    f"for {coating}: {details}."
                )

            unverifiable = [key for key in expected_common if key not in checkpoint]
            if unverifiable:
                unverifiable_by_coating[coating] = unverifiable
            status[coating] = (
                f"legacy checkpoint validated (epoch={legacy_epoch}; strict model load passed); "
                f"not recorded and therefore unverifiable: {', '.join(unverifiable)}"
            )
            print(
                f"Reference comparison ({coating}): LEGACY CHECK PASSED — "
                "held-out coating and strict model weights verified; old checkpoint "
                "does not record all training hyperparameters."
            )
        else:
            if checkpoint.get("training_objective") != "pixelwise_cross_entropy":
                raise RuntimeError(
                    f"Checkpoint for {coating} has unsupported training_objective="
                    f"{checkpoint.get('training_objective')!r}."
                )
            if checkpoint.get("checkpoint_selection") != "lowest_sample_weighted_validation_loss_all_images":
                raise RuntimeError(
                    f"Checkpoint for {coating} has unsupported checkpoint_selection="
                    f"{checkpoint.get('checkpoint_selection')!r}."
                )
            missing = [key for key in expected_common if key not in checkpoint]
            if missing:
                raise RuntimeError(
                    f"Corrected checkpoint for {coating} lacks metadata needed to verify "
                    f"a matched rerun: {missing}."
                )
            differences = {
                key: (checkpoint[key], expected)
                for key, expected in expected_common.items()
                if checkpoint[key] != expected
            }
            if differences:
                details = "; ".join(
                    f"{key}: previous={old!r}, checked={new!r}"
                    for key, (old, new) in differences.items()
                )
                raise RuntimeError(
                    f"SegFormer LOCO {coating}: corrected run settings differ from the "
                    f"existing checkpoint ({details}). Align settings before training."
                )
            status[coating] = f"corrected checkpoint matched: {checkpoint_path}"
            print(f"Reference comparison ({coating}): MATCHED")

        del checkpoint

    del architecture
    if unverifiable_by_coating:
        missing_details = "; ".join(
            f"{coating}: {', '.join(keys)}"
            for coating, keys in unverifiable_by_coating.items()
        )
        status["_note"] = (
            "Some legacy checkpoints omit training settings, so those settings could "
            "not be compared with the current configuration: " + missing_details + ". "
            "Verify these values against the configs.py used for the original training. "
            "Legacy checkpoints also do not record the configured EPOCHS/PATIENCE "
            "unless those fields are listed above."
        )
    else:
        status["_note"] = (
            "All training settings recorded in the legacy checkpoints matched the "
            "current configuration. Legacy checkpoint format does not record all "
            "configured schedule settings in every version; verify EPOCHS/PATIENCE "
            "against the original configs.py if they were not present in the checkpoint."
        )
    print(status["_note"])
    return status

def parse_args() -> argparse.Namespace:
    default_backend = "gloo" if os.name == "nt" else "nccl"
    parser = argparse.ArgumentParser(
        description="Train SegFormer on the four validated Paper 1 LOCO splits using DDP."
    )
    parser.add_argument(
        "--coatings",
        nargs="+",
        choices=COATINGS,
        default=list(COATINGS),
        help="Held-out coatings to train (default: all four).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default=default_backend)
    parser.add_argument("--master-port", type=int, default=12355)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Root directory. Checkpoints are written to segformer_loco_<coating>/best.pth; the default is SAVE_DIR.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow replacing outputs for the requested coatings in this output directory.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Audit configs, metadata, all four LOCO JSONs and image/mask paths without starting DDP.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.coatings) != len(set(args.coatings)):
        raise ValueError("Duplicate coatings were supplied.")
    if args.world_size < 1:
        raise ValueError("--world-size must be at least 1.")
    if not 1 <= args.master_port <= 65535:
        raise ValueError("--master-port must be between 1 and 65535.")

    # Run configuration and full data/split audit first. --validate-only can
    # therefore be used without initializing CUDA or spawning DDP workers.
    training_config = get_training_config(args.world_size)
    validated_splits, metadata, metadata_path, split_summary = load_and_validate_all_loco_splits()

    print("\nSegFormer LOCO preflight passed.")
    print(f"Project root: {BASE_DIR}")
    print(f"Metadata: {metadata_path}")
    print(f"LOCO split directory: {SPLIT_DIR}")
    print(f"Split audit: {json.dumps(split_summary, ensure_ascii=False)}")
    print(f"Training configuration: {json.dumps(training_config, ensure_ascii=False)}")
    print(f"Requested coatings: {args.coatings}")
    print(
        f"DDP: world_size={args.world_size}, backend={args.backend}, "
        f"master_port={args.master_port}"
    )

    reference_status = validate_reference_checkpoints(
        coatings=args.coatings,
        training_config=training_config,
        seed=args.seed,
        world_size=args.world_size,
    )
    print(f"Reference checkpoint audit: {json.dumps(reference_status, ensure_ascii=False)}")

    if args.validate_only:
        print("--validate-only requested: no output files were created and no GPU training started.")
        return

    if args.world_size < 2:
        raise ValueError("DDP training requires --world-size >= 2.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for DDP training.")
    if torch.cuda.device_count() < args.world_size:
        raise RuntimeError(
            f"Requested world_size={args.world_size}, but only "
            f"{torch.cuda.device_count()} CUDA device(s) are visible."
        )
    if args.backend == "nccl" and os.name == "nt":
        raise RuntimeError("NCCL is not available in native Windows PyTorch; use --backend gloo.")

    output_dir = make_output_dir(args.output_dir)

    # The user explicitly requested replacing the four existing best.pth files.
    # Protect them by default; --overwrite is required for an intentional rerun.
    existing_targets: list[Path] = []
    for coating in args.coatings:
        coating_dir = output_dir / f"segformer_loco_{coating}"
        for name in ("best.pth", "best.pth.tmp", "training_history_checked_final.csv", "training_summary_checked_final.json"):
            target = coating_dir / name
            if target.exists():
                existing_targets.append(target)
    if existing_targets and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing four-folder LOCO outputs: "
            + ", ".join(str(path) for path in existing_targets)
            + ". Add --overwrite to replace these selected coating outputs after reviewing them."
        )

    write_or_check_run_config(
        output_dir=output_dir,
        training_config=training_config,
        metadata_path=metadata_path,
        validated_splits=validated_splits,
        seed=args.seed,
        world_size=args.world_size,
        backend=args.backend,
        overwrite=args.overwrite,
    )

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args.master_port)
    print(f"Output root: {output_dir}")
    print("Checkpoint paths:")
    for coating in args.coatings:
        print(f"  {coating}: {output_dir / f'segformer_loco_{coating}' / 'best.pth'}")
    if args.overwrite and existing_targets:
        print("Overwrite authorized: existing selected coating outputs will be replaced.")
    print("Test partitions will not be loaded by the training/validation datasets.")

    mp.spawn(
        ddp_worker,
        args=(
            args.world_size,
            args.coatings,
            args.seed,
            args.backend,
            validated_splits,
            str(output_dir),
            training_config,
        ),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()
