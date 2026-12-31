"""Train SegFormer MiT-B0 on five validated Leave-One-Defect-Level-Out (LODO) folds using DDP.

Paper 1 protocol
----------------
- RGB corrosion segmentation with two semantic classes: background / corrosion.
- Five LODO folds: defect levels 0.03, 0.1, 0.3, 1 and 3 are held out in turn.
- Each fold contains all 526 images (506 corrosion-containing + 20 background-only).
- Physical specimen allocation per fold: 12 train / 4 validation / 4 test.
- Each partition is specimen-level. All images of a physical specimen remain together.
- Test contains one specimen from each coating at the held-out defect level.
- Validation contains one specimen per coating and covers the four non-held-out
  defect levels exactly once. Across folds, validation assignments are balanced.
- Background-only images are mapped to their corresponding physical specimens
  using the established A-E suffix mapping.
- Clean images remain in training/validation CrossEntropyLoss and are excluded
  from foreground Dice monitoring.
- Test paths and labels are audited, but test images are never loaded for training
  or validation and are not used for checkpoint selection.
- rust_percentage is not required or read. Coverage analyses should be calculated
  directly from the ground-truth masks in the evaluation/analysis stage.
- CrossEntropyLoss + AdamW + CosineAnnealingLR.
- Best checkpoint and early stopping use sample-weighted validation CrossEntropyLoss
  over ALL validation images. Validation Dice is monitor-only and macro-averaged
  over corrosion-containing validation images.
- DDP training sampler uses the same seed on all ranks, pads rather than drops
  samples, and the DataLoader retains each rank's final batch.
- Validation uses non-padding rank-strided shards, so every validation image is
  evaluated exactly once. Validation uses the unwrapped module to avoid DDP
  forward collectives when ranks have unequal validation batch counts.
- SegFormer's BatchNorm buffers are synchronized from rank 0 immediately before
  validation. The checkpoint therefore stores the buffers used for validation.

Output safety
-------------
Default output root:
    <SAVE_DIR>/segformer_lodo_checked_final/

Each fold is saved separately, for example:
    segformer_lodo_0.03/best.pth

Existing outputs are protected unless --overwrite is explicitly supplied.

Examples (native Windows, four GPUs):
    python train_segformer_lodo_ddp_checked_final.py --world-size 4 --backend gloo --validate-only
    python train_segformer_lodo_ddp_checked_final.py --defect-levels 0.03 0.1 --world-size 4 --backend gloo
    python train_segformer_lodo_ddp_checked_final.py --world-size 4 --backend gloo

Place this script in the project root or a subdirectory under it, where
shared_utils/ and configs.py (or configs/) can be found.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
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
from transformers import SegformerForSemanticSegmentation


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
        "Could not locate the project root. Place this script in the project root "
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


# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------
COATINGS = ("1F", "2U", "3S", "4C")
DEFECT_LEVELS = ("0.03", "0.1", "0.3", "1", "3")
DATASET_DIR = BASE_DIR / "dataset"
SPLIT_DIR = DATASET_DIR / "lodo_splits"
COMBINED_SPLIT_PATH = SPLIT_DIR / "lodo_splits.json"
DEFAULT_OUTPUT_DIR = Path(SAVE_DIR) / "segformer_lodo_checked_final"
RUN_CONFIG_FILENAME = "segformer_lodo_checked_final_run_config.json"
EXPECTED_TOTAL_IMAGES = 526
EXPECTED_DEFECT_IMAGES = 506
EXPECTED_BACKGROUND_IMAGES = 20
EXPECTED_BASE_SPECIMENS = 20
EXPECTED_BASE_COUNTS = {"train": 12, "val": 4, "test": 4}
EXPECTED_BACKGROUND_COUNTS = {"train": 12, "val": 4, "test": 4}
EXPECTED_PARTS = ("train", "val", "test")
BACKGROUND_SUFFIX_TO_LEVEL = {
    "A": "0.03",
    "B": "0.1",
    "C": "0.3",
    "D": "1",
    "E": "3",
}
BACKGROUND_PATTERN = re.compile(r"^(1F|2U|3S|4C)-0-0-([A-E])$")


# ---------------------------------------------------------------------------
# Project/data path helpers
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


def normalize_specimen_id(specimen_id: Any) -> str:
    name = str(specimen_id).strip().replace("\\", "/").split("/")[-1]
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    return name


def get_base_id(specimen_id: str) -> str:
    """Map an image-level ID to its physical specimen, including clean controls."""
    name = normalize_specimen_id(specimen_id)
    background_match = BACKGROUND_PATTERN.fullmatch(name)
    if background_match:
        coating, suffix = background_match.groups()
        return f"{coating}-{BACKGROUND_SUFFIX_TO_LEVEL[suffix]}"

    parts = name.split("-")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse image-level specimen_id: {specimen_id!r}")
    coating, defect_level = parts[0], parts[1]
    if coating not in COATINGS:
        raise ValueError(f"Unknown coating {coating!r} in specimen_id {specimen_id!r}.")
    if defect_level not in DEFECT_LEVELS:
        raise ValueError(
            f"Unknown defect level {defect_level!r} in specimen_id {specimen_id!r}."
        )
    return f"{coating}-{defect_level}"


def is_background_id(specimen_id: Any) -> bool:
    return BACKGROUND_PATTERN.fullmatch(normalize_specimen_id(specimen_id)) is not None


def split_base_id(base_id: str) -> tuple[str, str]:
    parts = str(base_id).split("-", maxsplit=1)
    if len(parts) != 2:
        raise ValueError(f"Invalid physical base_id: {base_id!r}")
    return parts[0], parts[1]


# ---------------------------------------------------------------------------
# Metadata and LODO split validation
# ---------------------------------------------------------------------------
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
        duplicates = metadata.loc[
            metadata["specimen_id"].duplicated(keep=False), "specimen_id"
        ].tolist()
        raise ValueError(f"Duplicate specimen_id values in metadata: {duplicates[:10]}")
    for column in ("image_path", "mask_path"):
        duplicate_names = metadata[column].map(basename).duplicated(keep=False)
        if duplicate_names.any():
            examples = metadata.loc[duplicate_names, column].tolist()
            raise ValueError(f"Duplicate {column} basenames: {examples[:10]}")

    metadata["base_id"] = metadata["specimen_id"].apply(get_base_id)
    metadata["is_background"] = metadata["specimen_id"].apply(is_background_id)

    # paint_type is optional. If present, verify it against the ID-derived coating.
    if "paint_type" in metadata.columns:
        metadata["paint_type"] = metadata["paint_type"].astype(str).str.strip()
        derived_coating = metadata["base_id"].map(lambda value: split_base_id(value)[0])
        bad = metadata["paint_type"] != derived_coating
        if bad.any():
            examples = metadata.loc[bad, ["specimen_id", "paint_type", "base_id"]].head(10)
            raise ValueError(
                "paint_type conflicts with coating encoded in specimen_id:\n"
                + examples.to_string(index=False)
            )

    background_count = int(metadata["is_background"].sum())
    defect_count = int((~metadata["is_background"]).sum())
    if background_count != EXPECTED_BACKGROUND_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_BACKGROUND_IMAGES} background-only images, found {background_count}."
        )
    if defect_count != EXPECTED_DEFECT_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_DEFECT_IMAGES} corrosion-containing images, found {defect_count}."
        )

    expected_bases = {
        f"{coating}-{level}" for coating in COATINGS for level in DEFECT_LEVELS
    }
    actual_bases = set(metadata["base_id"].unique())
    if actual_bases != expected_bases:
        raise ValueError(
            "Metadata physical specimens do not match the expected 4 coatings x 5 defect levels. "
            f"Missing={sorted(expected_bases - actual_bases)}, "
            f"unexpected={sorted(actual_bases - expected_bases)}."
        )

    bg_counts = metadata.loc[metadata["is_background"]].groupby("base_id").size().to_dict()
    if set(bg_counts) != expected_bases or any(count != 1 for count in bg_counts.values()):
        raise ValueError(
            "Expected exactly one background-only image mapped to each physical specimen. "
            f"Observed background mappings: {bg_counts}"
        )

    print("\nMetadata validation passed.")
    print(f"  Metadata images:          {len(metadata)}")
    print(f"  Corrosion-containing:     {defect_count}")
    print(f"  Background-only:          {background_count}")
    print(f"  Physical specimens:       {len(actual_bases)}")
    print("  Specimens per coating:")
    print(
        metadata[["base_id"]].drop_duplicates().assign(
            coating=lambda df: df["base_id"].map(lambda value: split_base_id(value)[0])
        ).groupby("coating")["base_id"].nunique().reindex(COATINGS).to_string()
    )
    return metadata, metadata_path


def ordered_metadata_rows(
    metadata_index: pd.DataFrame,
    image_ids: list[str],
    split_section: dict[str, Any],
    label: str,
) -> pd.DataFrame:
    ids = [str(value).strip() for value in image_ids]
    if not ids:
        raise ValueError(f"{label}: specimen list is empty.")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label}: duplicate image-level specimen IDs.")
    missing = [value for value in ids if value not in metadata_index.index]
    if missing:
        raise ValueError(f"{label}: IDs absent from metadata.csv: {missing[:10]}")
    rows = metadata_index.loc[ids].reset_index(drop=True)

    for split_key, metadata_key in (("images", "image_path"), ("masks", "mask_path")):
        expected = split_section.get(split_key)
        if not isinstance(expected, list) or len(expected) != len(rows):
            raise ValueError(
                f"{label}: {split_key} must be a list aligned with specimens ({len(rows)} rows)."
            )
        for specimen_id, split_path, metadata_path in zip(
            ids, expected, rows[metadata_key].tolist()
        ):
            if basename(split_path) != basename(metadata_path):
                raise ValueError(
                    f"{label}: {split_key} path mismatch for {specimen_id}: "
                    f"JSON={split_path!r}, metadata={metadata_path!r}"
                )
    return rows


def validate_one_lodo_fold(
    fold: dict[str, Any],
    fold_index: int,
    held_out_level: str,
    metadata: pd.DataFrame,
    metadata_index: pd.DataFrame,
    path_cache: dict[str, str],
) -> dict[str, Any]:
    fold_name = f"LODO fold {fold_index + 1} (held-out level {held_out_level})"
    if not isinstance(fold, dict):
        raise TypeError(f"{fold_name}: fold must be a JSON object.")
    if int(fold.get("fold", -1)) != fold_index:
        raise ValueError(
            f"{fold_name}: expected zero-based fold={fold_index}, got {fold.get('fold')!r}."
        )

    base_sets: dict[str, set[str]] = {}
    image_sets: dict[str, set[str]] = {}
    clean_counts: dict[str, int] = {}
    image_counts: dict[str, int] = {}
    normalized_fold = dict(fold)
    part_rows: dict[str, pd.DataFrame] = {}

    for part in EXPECTED_PARTS:
        section = fold.get(part)
        if not isinstance(section, dict):
            raise ValueError(f"{fold_name}: missing or invalid {part!r} section.")
        for key in ("images", "masks", "specimens", "base_ids"):
            if not isinstance(section.get(key), list):
                raise ValueError(f"{fold_name}/{part}: missing or invalid {key!r} list.")

        images = [str(value).strip() for value in section["images"]]
        masks = [str(value).strip() for value in section["masks"]]
        specimen_ids = [str(value).strip() for value in section["specimens"]]
        declared_base_list = [str(value).strip() for value in section["base_ids"]]
        declared_bases = set(declared_base_list)

        if len(declared_base_list) != len(declared_bases):
            raise ValueError(f"{fold_name}/{part}: duplicate base_ids.")
        if not images or not (len(images) == len(masks) == len(specimen_ids)):
            raise ValueError(
                f"{fold_name}/{part}: images/masks/specimens must be nonempty and aligned."
            )
        if len(set(specimen_ids)) != len(specimen_ids):
            raise ValueError(f"{fold_name}/{part}: duplicate image-level specimen IDs.")
        if len({basename(value) for value in images}) != len(images):
            raise ValueError(f"{fold_name}/{part}: duplicate image basenames.")
        if len({basename(value) for value in masks}) != len(masks):
            raise ValueError(f"{fold_name}/{part}: duplicate mask basenames.")

        derived_base_by_id = {value: get_base_id(value) for value in specimen_ids}
        derived_bases = set(derived_base_by_id.values())
        if derived_bases != declared_bases:
            raise ValueError(
                f"{fold_name}/{part}: base_ids do not match specimen IDs. "
                f"Missing={sorted(derived_bases - declared_bases)}, "
                f"unexpected={sorted(declared_bases - derived_bases)}"
            )
        if len(derived_bases) != EXPECTED_BASE_COUNTS[part]:
            raise ValueError(
                f"{fold_name}/{part}: expected {EXPECTED_BASE_COUNTS[part]} physical specimens, "
                f"found {len(derived_bases)}."
            )

        rows = ordered_metadata_rows(
            metadata_index, specimen_ids, section, f"{fold_name} {part}"
        )
        resolved_images: list[str] = []
        resolved_masks: list[str] = []
        for specimen_id, image_path, mask_path, (_, metadata_row) in zip(
            specimen_ids, images, masks, rows.iterrows()
        ):
            # Resolve both split and metadata paths to real files and ensure they
            # identify exactly the same file, not merely similarly named paths.
            split_image = resolve_data_file(image_path, f"{fold_name} image {specimen_id}", path_cache)
            meta_image = resolve_data_file(
                metadata_row["image_path"], f"metadata image {specimen_id}", path_cache
            )
            split_mask = resolve_data_file(mask_path, f"{fold_name} mask {specimen_id}", path_cache)
            meta_mask = resolve_data_file(
                metadata_row["mask_path"], f"metadata mask {specimen_id}", path_cache
            )
            if not os.path.samefile(split_image, meta_image):
                raise ValueError(f"{fold_name}/{part}: image path resolves differently for {specimen_id}.")
            if not os.path.samefile(split_mask, meta_mask):
                raise ValueError(f"{fold_name}/{part}: mask path resolves differently for {specimen_id}.")
            resolved_images.append(split_image)
            resolved_masks.append(split_mask)

        normalized_section = dict(section)
        normalized_section["images"] = resolved_images
        normalized_section["masks"] = resolved_masks
        normalized_section["specimens"] = specimen_ids
        normalized_section["base_ids"] = sorted(declared_bases)
        normalized_fold[part] = normalized_section

        base_sets[part] = derived_bases
        image_sets[part] = set(specimen_ids)
        clean_count = sum(is_background_id(value) for value in specimen_ids)
        clean_counts[part] = int(clean_count)
        image_counts[part] = len(specimen_ids)
        part_rows[part] = rows

        expected_clean = EXPECTED_BACKGROUND_COUNTS[part]
        if clean_count != expected_clean:
            raise ValueError(
                f"{fold_name}/{part}: expected {expected_clean} background-only images, "
                f"found {clean_count}."
            )

    # No image- or specimen-level overlap between partitions.
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if image_sets[left] & image_sets[right]:
            raise ValueError(f"{fold_name}: image-level leakage between {left} and {right}.")
        if base_sets[left] & base_sets[right]:
            raise ValueError(f"{fold_name}: specimen-level leakage between {left} and {right}.")

    if base_sets["train"] | base_sets["val"] | base_sets["test"] != set(metadata["base_id"].unique()):
        raise ValueError(f"{fold_name}: train/val/test do not partition all 20 specimens.")
    if set().union(*image_sets.values()) != set(metadata["specimen_id"].tolist()):
        raise ValueError(f"{fold_name}: train/val/test do not partition all metadata images.")
    if sum(image_counts.values()) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{fold_name}: expected 526 total images, got {sum(image_counts.values())}.")

    expected_test_bases = {f"{coating}-{held_out_level}" for coating in COATINGS}
    if base_sets["test"] != expected_test_bases:
        raise ValueError(
            f"{fold_name}: test set must contain exactly {sorted(expected_test_bases)}, "
            f"found {sorted(base_sets['test'])}."
        )

    # One test and one validation specimen per coating; three train specimens.
    train_per_coating = Counter(split_base_id(value)[0] for value in base_sets["train"])
    val_per_coating = Counter(split_base_id(value)[0] for value in base_sets["val"])
    test_per_coating = Counter(split_base_id(value)[0] for value in base_sets["test"])
    if train_per_coating != Counter({coating: 3 for coating in COATINGS}):
        raise ValueError(f"{fold_name}: expected 3 train specimens per coating, found {dict(train_per_coating)}.")
    if val_per_coating != Counter({coating: 1 for coating in COATINGS}):
        raise ValueError(f"{fold_name}: expected 1 validation specimen per coating, found {dict(val_per_coating)}.")
    if test_per_coating != Counter({coating: 1 for coating in COATINGS}):
        raise ValueError(f"{fold_name}: expected 1 test specimen per coating, found {dict(test_per_coating)}.")

    val_levels = {split_base_id(value)[1] for value in base_sets["val"]}
    expected_val_levels = set(DEFECT_LEVELS) - {held_out_level}
    if val_levels != expected_val_levels or len(val_levels) != 4:
        raise ValueError(
            f"{fold_name}: validation must cover each non-held-out defect level once. "
            f"Expected={sorted(expected_val_levels)}, found={sorted(val_levels)}."
        )
    if any(split_base_id(value)[1] == held_out_level for value in base_sets["train"] | base_sets["val"]):
        raise ValueError(f"{fold_name}: held-out defect level leaked into train/validation.")

    # Exactly one clean image is mapped to each physical specimen in each split.
    for part in EXPECTED_PARTS:
        mapped_bg_bases = {
            get_base_id(value)
            for value in part_rows[part]["specimen_id"].tolist()
            if is_background_id(value)
        }
        if mapped_bg_bases != base_sets[part]:
            raise ValueError(
                f"{fold_name}/{part}: background-only images do not map one-to-one "
                "to the physical specimens in that partition."
            )

    return {
        "held_out_defect_level": held_out_level,
        "fold_index": fold_index,
        "split_path": str(COMBINED_SPLIT_PATH.resolve()),
        "fold": normalized_fold,
        "image_counts": image_counts,
        "base_counts": {part: len(base_sets[part]) for part in EXPECTED_PARTS},
        "clean_counts": clean_counts,
        "base_ids": {part: sorted(base_sets[part]) for part in EXPECTED_PARTS},
        "validation_base_ids": sorted(base_sets["val"]),
        "test_image_ids": sorted(image_sets["test"]),
        "test_base_ids": sorted(base_sets["test"]),
    }


def load_and_validate_all_lodo_splits() -> tuple[dict[str, dict[str, Any]], pd.DataFrame, Path, dict[str, Any]]:
    metadata, metadata_path = load_and_validate_metadata()
    if not COMBINED_SPLIT_PATH.is_file():
        raise FileNotFoundError(
            f"Combined LODO split JSON not found: {COMBINED_SPLIT_PATH}. "
            "Run create_lodo_splits.py first."
        )
    with COMBINED_SPLIT_PATH.open("r", encoding="utf-8") as handle:
        split_folds = json.load(handle)
    if not isinstance(split_folds, list) or len(split_folds) != len(DEFECT_LEVELS):
        raise ValueError(
            f"Expected exactly {len(DEFECT_LEVELS)} folds in {COMBINED_SPLIT_PATH}, "
            f"found {len(split_folds) if isinstance(split_folds, list) else type(split_folds).__name__}."
        )

    metadata_index = metadata.set_index("specimen_id", drop=False)
    path_cache: dict[str, str] = {}
    validated: dict[str, dict[str, Any]] = {}
    all_test_ids: list[str] = []
    all_test_bases: list[str] = []
    validation_levels_by_coating: dict[str, list[str]] = {coating: [] for coating in COATINGS}
    fold_summaries: list[dict[str, Any]] = []

    for fold_index, held_out_level in enumerate(DEFECT_LEVELS):
        fold = split_folds[fold_index]
        result = validate_one_lodo_fold(
            fold=fold,
            fold_index=fold_index,
            held_out_level=held_out_level,
            metadata=metadata,
            metadata_index=metadata_index,
            path_cache=path_cache,
        )
        validated[held_out_level] = result
        all_test_ids.extend(result["test_image_ids"])
        all_test_bases.extend(result["test_base_ids"])
        for base_id in result["validation_base_ids"]:
            coating, level = split_base_id(base_id)
            validation_levels_by_coating[coating].append(level)

        fold_summaries.append(
            {
                "fold": fold_index + 1,
                "held_out_defect_level": held_out_level,
                "images": result["image_counts"],
                "base_specimens": result["base_counts"],
                "background_images": result["clean_counts"],
                "train_base_ids": result["base_ids"]["train"],
                "val_base_ids": result["base_ids"]["val"],
                "test_base_ids": result["base_ids"]["test"],
            }
        )

    metadata_ids = set(metadata["specimen_id"].tolist())
    metadata_bases = set(metadata["base_id"].unique())
    if len(all_test_ids) != EXPECTED_TOTAL_IMAGES or set(all_test_ids) != metadata_ids:
        raise ValueError(
            "Across five LODO folds, test sets must cover all 526 image IDs exactly once. "
            f"Rows={len(all_test_ids)}, unique={len(set(all_test_ids))}, "
            f"missing={len(metadata_ids - set(all_test_ids))}."
        )
    if (
        len(all_test_bases) != EXPECTED_BASE_SPECIMENS
        or len(set(all_test_bases)) != EXPECTED_BASE_SPECIMENS
        or set(all_test_bases) != metadata_bases
    ):
        raise ValueError("Across five LODO folds, all 20 physical specimens must be tested exactly once.")

    # Verify the balanced validation schedule from create_lodo_splits.py.
    for coating, levels in validation_levels_by_coating.items():
        if len(levels) != len(DEFECT_LEVELS) or set(levels) != set(DEFECT_LEVELS):
            raise ValueError(
                f"Validation allocation is not balanced for {coating}: "
                f"expected each defect level once across folds, found {levels}."
            )

    split_summary = {
        "total_images": EXPECTED_TOTAL_IMAGES,
        "corrosion_containing_images": EXPECTED_DEFECT_IMAGES,
        "background_only_images": EXPECTED_BACKGROUND_IMAGES,
        "physical_specimens": EXPECTED_BASE_SPECIMENS,
        "test_images_across_folds": len(all_test_ids),
        "test_images_unique_across_folds": len(set(all_test_ids)),
        "validation_defect_levels_by_coating": validation_levels_by_coating,
        "folds": fold_summaries,
    }
    return validated, metadata, metadata_path, split_summary


# ---------------------------------------------------------------------------
# Training configuration and DDP helpers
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
        "sampler_seed": "shared_across_ranks_per_fold",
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
    reduction_device = device if backend == "nccl" else torch.device("cpu")
    values = torch.tensor(
        [float(local_sum), float(local_count)], dtype=torch.float64, device=reduction_device
    )
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    total_count = int(round(float(values[1].item())))
    if total_count == 0:
        return float("nan"), 0
    return float((values[0] / values[1]).item()), total_count


def synchronize_model_buffers(module: nn.Module, backend: str) -> None:
    """Broadcast BatchNorm buffers from rank 0 before unwrapped validation."""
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
# One LODO fold training
# ---------------------------------------------------------------------------
def train_one_fold(
    rank: int,
    world_size: int,
    backend: str,
    held_out_level: str,
    validated_split: dict[str, Any],
    base_seed: int,
    fold_seed: int,
    output_dir: Path,
    training_config: dict[str, Any],
) -> dict[str, Any]:
    is_main = rank == 0
    device = torch.device(f"cuda:{rank}")
    process_seed = set_seed(fold_seed, rank)
    fold = validated_split["fold"]
    train_section = fold["train"]
    val_section = fold["val"]

    # Test images are intentionally not instantiated in a Dataset/DataLoader.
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

    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=int(fold_seed),
        drop_last=False,
    )
    val_indices = list(range(rank, len(val_dataset), world_size))
    val_subset = Subset(val_dataset, val_indices)

    train_generator = torch.Generator().manual_seed(int(fold_seed) + rank)
    val_generator = torch.Generator().manual_seed(int(fold_seed) + 10_000 + rank)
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
            f"LODO {held_out_level}: empty train/validation loader on rank {rank}. "
            f"train={len(train_dataset)}, val shard={len(val_subset)}."
        )

    train_dataset_count = len(train_dataset)
    val_dataset_count = len(val_dataset)
    train_padding = train_sampler.total_size - train_dataset_count
    fold_output_dir = output_dir / f"segformer_lodo_{held_out_level}"

    directory_error: str | None = None
    if is_main:
        try:
            fold_output_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            directory_error = f"{type(exc).__name__}: {exc}"
    directory_status = [directory_error]
    dist.broadcast_object_list(directory_status, src=0)
    if directory_status[0] is not None:
        raise RuntimeError(
            f"LODO {held_out_level}: cannot create output directory: {directory_status[0]}"
        )

    if is_main:
        print("\n" + "=" * 78)
        print(f"SegFormer MiT-B0 | LODO held-out defect level: {held_out_level}")
        print("=" * 78)
        print(f"Images train/val/test: {validated_split['image_counts']}")
        print(f"Base specimens train/val/test: {validated_split['base_counts']}")
        print(f"Background-only images train/val/test: {validated_split['clean_counts']}")
        print(f"Validation specimens: {validated_split['base_ids']['val']}")
        print(f"Test specimens: {validated_split['base_ids']['test']}")
        print(
            f"Train sampler: {train_dataset_count} original images, {train_padding} "
            f"padding occurrence(s), {train_sampler.num_samples} samples/rank; "
            "DataLoader drop_last=False"
        )
        print(
            f"Validation: {val_dataset_count} images, non-padding rank-strided shards; "
            f"rank {rank} receives {len(val_subset)}"
        )
        print(
            f"Batch/GPU={batch_size}; nominal global batch={batch_size * world_size}; "
            f"LR={training_config['learning_rate']:g}; WD={training_config['weight_decay']:g}; "
            f"fold seed={fold_seed}; process seed(rank {rank})={process_seed}"
        )
        print(
            f"DDP backend={backend}; world_size={world_size}; device={device}"
        )
        print(
            "Checkpoint selection: lowest sample-weighted validation CE across all "
            "validation images; early stopping on the same loss; Dice is monitor-only."
        )
        print("Clean images are included in train/validation loss and excluded from Dice.")
        print("BatchNorm buffers are synchronized from rank 0 immediately before validation.")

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
        optimizer, T_max=int(training_config["epochs"])
    )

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
        raise RuntimeError(
            f"LODO {held_out_level}: cannot initialize training history: {history_open_status[0]}"
        )

    try:
        for epoch_index in range(int(training_config["epochs"])):
            epoch_number = epoch_index + 1
            epochs_run = epoch_number
            train_sampler.set_epoch(epoch_index)
            model.train()
            local_train_sum = 0.0
            local_train_count = 0

            train_iterator = tqdm(
                train_loader,
                desc=f"LODO {held_out_level} | epoch {epoch_number}/{training_config['epochs']}",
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
                        f"Non-finite training loss: LODO={held_out_level}, epoch={epoch_number}."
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
                    f"LODO {held_out_level}/epoch {epoch_number}: expected "
                    f"{train_sampler.total_size} training sample occurrences after sampler "
                    f"padding, observed {global_train_count}."
                )
            if not np.isfinite(avg_train_loss):
                raise RuntimeError(f"LODO {held_out_level}: non-finite aggregated training loss.")

            # Validate the synchronized rank-0 BatchNorm state with the unwrapped model.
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
                            f"Non-finite validation loss: LODO={held_out_level}, epoch={epoch_number}."
                        )
                    batch_count = int(images.shape[0])
                    local_val_loss_sum += float(val_loss.item()) * batch_count
                    local_val_count += batch_count

                    predictions = logits.argmax(dim=1)
                    for prediction, target in zip(predictions, masks):
                        # Background-only controls contribute to CE but not foreground Dice.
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

            avg_val_loss, global_val_count = reduce_sum_count(
                local_val_loss_sum, local_val_count, device, backend
            )
            avg_val_dice, global_val_dice_count = reduce_sum_count(
                local_val_dice_sum, local_val_dice_count, device, backend
            )
            if global_val_count != val_dataset_count:
                raise RuntimeError(
                    f"LODO {held_out_level}/epoch {epoch_number}: validation evaluated "
                    f"{global_val_count} images, expected exactly {val_dataset_count}."
                )
            if global_val_dice_count <= 0:
                raise RuntimeError(
                    f"LODO {held_out_level}/epoch {epoch_number}: no corrosion-containing "
                    "validation images were found; cannot monitor validation Dice."
                )
            if not np.isfinite(avg_val_loss) or not np.isfinite(avg_val_dice):
                raise RuntimeError(f"LODO {held_out_level}/epoch {epoch_number}: non-finite validation metric.")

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
                            "model": model.module.state_dict(),
                            "model_name": model_name,
                            "training_objective": "pixelwise_cross_entropy",
                            "num_labels": 2,
                            "protocol": "LODO",
                            "held_out_defect_level": held_out_level,
                            "fold_index": int(validated_split["fold_index"]),
                            "fold_number": int(validated_split["fold_index"]) + 1,
                            "train_base_ids": validated_split["base_ids"]["train"],
                            "val_base_ids": validated_split["base_ids"]["val"],
                            "test_base_ids": validated_split["base_ids"]["test"],
                            "epoch": epoch_number,
                            "best_epoch_by_loss": best_epoch_by_loss,
                            "best_val_loss": float(best_val_loss),
                            "val_dice": float(avg_val_dice),
                            "val_dice_at_best_loss": float(best_val_dice_at_best_loss),
                            "best_val_dice_observed": float(best_val_dice_observed),
                            "best_epoch_by_dice_observed": best_epoch_by_dice,
                            "checkpoint_selection": "lowest_sample_weighted_validation_loss_all_images",
                            "early_stopping_metric": "sample_weighted_validation_loss_all_images",
                            "seed": int(fold_seed),
                            "base_seed": int(base_seed),
                            "fold_seed": int(fold_seed),
                            "process_seed_rank0": int(fold_seed),
                            "sampler_seed": int(fold_seed),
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
                    except Exception as exc:
                        save_error = f"{type(exc).__name__}: {exc}"
                status = [save_error]
                dist.broadcast_object_list(status, src=0)
                if status[0] is not None:
                    raise RuntimeError(
                        f"LODO {held_out_level}: rank-0 checkpoint save failed: {status[0]}"
                    )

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
                        f"LODO {held_out_level} | Epoch {epoch_number:03d}/{training_config['epochs']} | "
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
                raise RuntimeError(
                    f"LODO {held_out_level}: rank-0 training-history write failed: {log_status[0]}"
                )

            if patience_counter >= int(training_config["early_stopping_patience"]):
                if is_main:
                    print(
                        f"Early stopping LODO {held_out_level} at epoch {epoch_number}; "
                        f"best-loss epoch={best_epoch_by_loss}, "
                        f"best validation loss={best_val_loss:.6f}."
                    )
                break
    finally:
        if history_handle is not None:
            history_handle.close()

    dist.barrier()
    if not checkpoint_path.is_file():
        raise RuntimeError(f"LODO {held_out_level}: no best checkpoint saved at {checkpoint_path}.")

    result = {
        "protocol": "LODO",
        "held_out_defect_level": held_out_level,
        "fold_number": int(validated_split["fold_index"]) + 1,
        "train_base_ids": validated_split["base_ids"]["train"],
        "val_base_ids": validated_split["base_ids"]["val"],
        "test_base_ids": validated_split["base_ids"]["test"],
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
        "base_seed": int(base_seed),
        "fold_seed": int(fold_seed),
        "process_seed_rank0": int(fold_seed),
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
            print(f"Finished LODO {held_out_level}. Best checkpoint: {checkpoint_path}")
            print(f"Training summary: {summary_path}")
        except Exception as exc:
            summary_error = f"{type(exc).__name__}: {exc}"
    summary_status = [summary_error]
    dist.broadcast_object_list(summary_status, src=0)
    if summary_status[0] is not None:
        raise RuntimeError(
            f"LODO {held_out_level}: rank-0 summary write failed: {summary_status[0]}"
        )

    del model, optimizer, scheduler, train_loader, val_loader, train_sampler, val_subset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def ddp_worker(
    rank: int,
    world_size: int,
    defect_levels: list[str],
    seed: int,
    backend: str,
    validated_splits: dict[str, dict[str, Any]],
    output_dir: str,
    training_config: dict[str, Any],
) -> None:
    setup_ddp(rank, world_size, backend)
    try:
        for fold_index, held_out_level in enumerate(DEFECT_LEVELS):
            if held_out_level not in defect_levels:
                continue
            # Match the fold-specific seed schedule used by the five-fold CV
            # trainer: base seed + (zero-based fold index * world size).
            fold_seed = int(seed) + fold_index * int(world_size)
            train_one_fold(
                rank=rank,
                world_size=world_size,
                backend=backend,
                held_out_level=held_out_level,
                validated_split=validated_splits[held_out_level],
                base_seed=seed,
                fold_seed=fold_seed,
                output_dir=Path(output_dir),
                training_config=training_config,
            )
    finally:
        cleanup_ddp()


# ---------------------------------------------------------------------------
# Output manifest and CLI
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
    selected_levels: list[str],
    overwrite: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / RUN_CONFIG_FILENAME
    payload = {
        "script": Path(__file__).name,
        "protocol": "Leave-One-Defect-Level-Out (LODO)",
        "project_root": str(BASE_DIR),
        "output_directory": str(output_dir.resolve()),
        "checkpoint_layout": "segformer_lodo_<defect_level>/best.pth",
        "metadata_path": str(metadata_path),
        "split_directory": str(SPLIT_DIR.resolve()),
        "combined_split_path": str(COMBINED_SPLIT_PATH.resolve()),
        "folds": {
            level: {
                "fold_index": validated_splits[level]["fold_index"],
                "image_counts": validated_splits[level]["image_counts"],
                "base_counts": validated_splits[level]["base_counts"],
                "clean_counts": validated_splits[level]["clean_counts"],
                "train_base_ids": validated_splits[level]["base_ids"]["train"],
                "val_base_ids": validated_splits[level]["base_ids"]["val"],
                "test_base_ids": validated_splits[level]["base_ids"]["test"],
            }
            for level in DEFECT_LEVELS
        },
        "selected_defect_levels_for_this_run": selected_levels,
        "base_seed": int(seed),
        "fold_seed_schedule": "base_seed + zero_based_fold_index * world_size",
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
                "is intentional."
            )

    temporary_path = config_path.with_suffix(config_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    os.replace(temporary_path, config_path)
    print(f"Run manifest saved: {config_path}")


def parse_args() -> argparse.Namespace:
    default_backend = "gloo" if os.name == "nt" else "nccl"
    parser = argparse.ArgumentParser(
        description="Train SegFormer on the five validated Paper 1 LODO splits using DDP."
    )
    parser.add_argument(
        "--defect-levels",
        nargs="+",
        choices=DEFECT_LEVELS,
        default=list(DEFECT_LEVELS),
        help="Held-out defect levels to train (default: all five).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--backend", choices=("gloo", "nccl"), default=default_backend)
    parser.add_argument("--master-port", type=int, default=12356)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output root. Each fold is written to segformer_lodo_<defect_level>/.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow replacing outputs for the selected LODO folds.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Audit configs, metadata, all five LODO splits and image/mask paths without GPU training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.defect_levels) != len(set(args.defect_levels)):
        raise ValueError("Duplicate defect levels were supplied.")
    if args.world_size < 1:
        raise ValueError("--world-size must be at least 1.")
    if not 1 <= args.master_port <= 65535:
        raise ValueError("--master-port must be between 1 and 65535.")

    training_config = get_training_config(args.world_size)
    validated_splits, metadata, metadata_path, split_summary = load_and_validate_all_lodo_splits()

    print("\nSegFormer LODO preflight passed.")
    print(f"Project root: {BASE_DIR}")
    print(f"Metadata: {metadata_path}")
    print(f"Combined LODO splits: {COMBINED_SPLIT_PATH}")
    print(f"Split audit: {json.dumps(split_summary, ensure_ascii=False)}")
    print(f"Training configuration: {json.dumps(training_config, ensure_ascii=False)}")
    print(f"Requested held-out defect levels: {args.defect_levels}")
    print(
        f"DDP: world_size={args.world_size}, backend={args.backend}, "
        f"master_port={args.master_port}"
    )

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
    existing_targets: list[Path] = []
    target_names = (
        "best.pth",
        "best.pth.tmp",
        "training_history_checked_final.csv",
        "training_summary_checked_final.json",
    )
    for level in args.defect_levels:
        fold_dir = output_dir / f"segformer_lodo_{level}"
        for name in target_names:
            target = fold_dir / name
            if target.exists():
                existing_targets.append(target)
    if existing_targets and not args.overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing LODO outputs: "
            + ", ".join(str(path) for path in existing_targets)
            + ". Add --overwrite only after reviewing the existing files."
        )

    write_or_check_run_config(
        output_dir=output_dir,
        training_config=training_config,
        metadata_path=metadata_path,
        validated_splits=validated_splits,
        seed=args.seed,
        world_size=args.world_size,
        backend=args.backend,
        selected_levels=args.defect_levels,
        overwrite=args.overwrite,
    )

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(args.master_port)
    print(f"Output root: {output_dir}")
    print("Checkpoint paths:")
    for level in args.defect_levels:
        print(f"  defect level {level}: {output_dir / f'segformer_lodo_{level}' / 'best.pth'}")
    if args.overwrite and existing_targets:
        print("Overwrite authorized for selected LODO fold outputs.")
    print("Test partitions are audited but are not loaded by training/validation datasets.")

    mp.spawn(
        ddp_worker,
        args=(
            args.world_size,
            args.defect_levels,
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
