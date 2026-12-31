"""Evaluate native Mask2Former (Swin-Tiny) on five LODO test folds.

Evaluation protocol
-------------------
- Reads the five held-out defect-level folds from dataset/lodo_splits/lodo_splits.json.
- Loads only each fold's held-out test images for inference.
- Loads checkpoints produced by train_mask2former_lodo_native_ddp_checked_final.py:
      <checkpoint-dir>/mask2former_lodo_<defect_level>/best.pth
- Verifies the native Mask2Former objective, two semantic classes, model name,
  held-out defect level, fold number and train/validation/test specimen IDs.
- Uses Mask2Former's native query-based semantic scores for inference.
- Dice/IoU/Precision/Recall are summarized over corrosion-containing images only,
  determined from the actual ground-truth masks.
- Coverage MAE and signed coverage bias are calculated directly from the
  evaluation-resolution binary GT/predicted masks over all test images,
  including background-only controls.
- metadata['rust_percentage'] is neither required nor used.
- Reports per-defect-level metrics, macro mean +/- sample SD across the five
  held-out defect levels, and image-wise means across all evaluated images.

Default checkpoint layout:
    <SAVE_DIR>/mask2former_lodo_native_checked_final/
        mask2former_lodo_0.03/best.pth
        mask2former_lodo_0.1/best.pth
        mask2former_lodo_0.3/best.pth
        mask2former_lodo_1/best.pth
        mask2former_lodo_3/best.pth

Examples:
    python eval_mask2former_lodo_native_checked_final.py
    python eval_mask2former_lodo_native_checked_final.py --defect-levels 0.03 0.1
    python eval_mask2former_lodo_native_checked_final.py --checkpoint-dir "..." --output-dir "..."
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import Mask2FormerForUniversalSegmentation


def has_project_layout(path: Path) -> bool:
    has_config = (path / "configs.py").is_file() or (path / "configs").is_dir()
    return (path / "shared_utils").is_dir() and has_config


def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if has_project_layout(candidate):
            return candidate
    raise FileNotFoundError(
        "Could not locate project root containing shared_utils/ and configs.py or configs/."
    )


BASE_DIR = find_project_root()
sys.path.insert(0, str(BASE_DIR))

from configs import DEVICE, METADATA_PATH, MODEL_CONFIGS, SAVE_DIR  # noqa: E402
from shared_utils import augmentation as augmentation_module  # noqa: E402
from shared_utils.augmentation import get_val_transform  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402
from mask2former_native_utils import (  # noqa: E402
    TRAINING_OBJECTIVE,
    mask2former_semantic_scores,
    prepare_binary_masks,
    require_native_checkpoint,
)


COATINGS = ("1F", "2U", "3S", "4C")
DEFECT_LEVELS = ("0.03", "0.1", "0.3", "1", "3")
EXPECTED_TOTAL_IMAGES = 526
EXPECTED_CORROSION_IMAGES = 506
EXPECTED_BACKGROUND_IMAGES = 20
EXPECTED_PHYSICAL_SPECIMENS = 20
EXPECTED_BASE_COUNTS = {"train": 12, "val": 4, "test": 4}
EXPECTED_BACKGROUND_COUNTS = {"train": 12, "val": 4, "test": 4}
EXPECTED_PROTOCOL = "LODO"
EXPECTED_CHECKPOINT_SELECTION = "lowest_sample_weighted_validation_native_loss_all_images"
BACKGROUND_SUFFIX_TO_LEVEL = {"A": "0.03", "B": "0.1", "C": "0.3", "D": "1", "E": "3"}
BACKGROUND_PATTERN = re.compile(r"^(1F|2U|3S|4C)-0-0-([A-E])$")

DATASET_DIR = BASE_DIR / "dataset"
SPLIT_DIR = DATASET_DIR / "lodo_splits"
COMBINED_SPLIT_PATH = SPLIT_DIR / "lodo_splits.json"


def resolve_config_path(value: Any, label: str) -> Path:
    path = Path(str(value)).expanduser()
    candidates = (path,) if path.is_absolute() else (Path.cwd() / path, BASE_DIR / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot find {label} {str(value)!r}. Checked: " + "; ".join(map(str, candidates)))


def resolve_output_path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (BASE_DIR / path).resolve()


def basename(value: Any) -> str:
    return str(value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def normalize_id(value: Any) -> str:
    name = str(value).strip().replace("\\", "/").split("/")[-1]
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        if name.lower().endswith(ext):
            return name[:-len(ext)]
    return name


def is_background_id(value: Any) -> bool:
    return BACKGROUND_PATTERN.fullmatch(normalize_id(value)) is not None


def get_base_id(specimen_id: Any) -> str:
    name = normalize_id(specimen_id)
    match = BACKGROUND_PATTERN.fullmatch(name)
    if match:
        coating, suffix = match.groups()
        return f"{coating}-{BACKGROUND_SUFFIX_TO_LEVEL[suffix]}"
    parts = name.split("-")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse image-level specimen_id: {specimen_id!r}")
    coating, level = parts[0], parts[1]
    if coating not in COATINGS or level not in DEFECT_LEVELS:
        raise ValueError(f"Unexpected coating/defect level in specimen_id: {specimen_id!r}")
    return f"{coating}-{level}"


def split_base_id(base_id: str) -> tuple[str, str]:
    parts = str(base_id).split("-", 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid physical base_id: {base_id!r}")
    return parts[0], parts[1]


def resolve_dataset_file(value: Any, label: str, cache: dict[str, str]) -> str:
    raw = str(value).strip()
    if not raw:
        raise ValueError(f"Empty {label} path.")
    if raw in cache:
        return cache[raw]
    path = Path(raw).expanduser()
    candidates = (path,) if path.is_absolute() else (DATASET_DIR / path, BASE_DIR / path, Path.cwd() / path)
    for candidate in candidates:
        if candidate.is_file():
            resolved = str(candidate.resolve())
            cache[raw] = resolved
            return resolved
    raise FileNotFoundError(f"Missing {label}: {raw!r}. Checked: " + "; ".join(str(p) for p in candidates))


def load_metadata() -> tuple[pd.DataFrame, Path]:
    metadata_path = resolve_config_path(METADATA_PATH, "metadata.csv")
    metadata = pd.read_csv(metadata_path)
    required = {"specimen_id", "image_path", "mask_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing required columns: {sorted(missing)}")
    if len(metadata) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"Expected 526 metadata rows, found {len(metadata)}.")
    if metadata[list(required)].isna().any().any():
        raise ValueError("metadata.csv contains missing specimen_id/image_path/mask_path values.")
    metadata = metadata.copy()
    for column in required:
        metadata[column] = metadata[column].astype(str).str.strip()
    if metadata["specimen_id"].duplicated().any():
        raise ValueError("metadata.csv contains duplicate image-level specimen_id values.")
    for column in ("image_path", "mask_path"):
        if metadata[column].map(basename).duplicated().any():
            raise ValueError(f"metadata.csv contains duplicate {column} basenames.")
    metadata["base_id"] = metadata["specimen_id"].map(get_base_id)
    metadata["is_background_id"] = metadata["specimen_id"].map(is_background_id)
    derived_coatings = metadata["base_id"].map(lambda value: split_base_id(value)[0])
    if "paint_type" in metadata.columns:
        observed_paints = metadata["paint_type"].astype(str).str.strip()
        mismatch = observed_paints != derived_coatings
        if mismatch.any():
            examples = metadata.loc[mismatch, ["specimen_id", "paint_type"]].head(10)
            raise ValueError("metadata paint_type disagrees with specimen_id:\n" + examples.to_string(index=False))
    if "defect_level" in metadata.columns:
        observed_levels = pd.to_numeric(metadata["defect_level"], errors="coerce").to_numpy(dtype=float)
        expected_levels = np.asarray([
            0.0 if is_background else float(split_base_id(base_id)[1])
            for base_id, is_background in zip(metadata["base_id"], metadata["is_background_id"])
        ], dtype=float)
        mismatch = (~np.isfinite(observed_levels)) | (~np.isclose(observed_levels, expected_levels, rtol=0.0, atol=1e-9))
        if mismatch.any():
            examples = metadata.loc[mismatch, ["specimen_id", "defect_level"]].head(10)
            raise ValueError("metadata defect_level disagrees with specimen_id/background coding:\n" + examples.to_string(index=False))
    expected_bases = {f"{coating}-{level}" for coating in COATINGS for level in DEFECT_LEVELS}
    actual_bases = set(metadata["base_id"].unique())
    if actual_bases != expected_bases:
        raise ValueError(
            f"Metadata specimen set mismatch. Missing={sorted(expected_bases - actual_bases)}, "
            f"unexpected={sorted(actual_bases - expected_bases)}"
        )
    counts = metadata["is_background_id"].value_counts().to_dict()
    if int(counts.get(True, 0)) != EXPECTED_BACKGROUND_IMAGES or int(counts.get(False, 0)) != EXPECTED_CORROSION_IMAGES:
        raise ValueError(f"Expected 506 corrosion-containing IDs + 20 background IDs; observed {counts}.")
    bg_by_base = metadata.loc[metadata["is_background_id"]].groupby("base_id").size().to_dict()
    if set(bg_by_base) != expected_bases or any(int(value) != 1 for value in bg_by_base.values()):
        raise ValueError("Each physical specimen must map to exactly one background-only image ID.")
    return metadata, metadata_path


def load_and_validate_splits(metadata: pd.DataFrame) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if not COMBINED_SPLIT_PATH.is_file():
        raise FileNotFoundError(f"Combined LODO split JSON not found: {COMBINED_SPLIT_PATH}")
    with COMBINED_SPLIT_PATH.open("r", encoding="utf-8") as handle:
        folds = json.load(handle)
    if not isinstance(folds, list) or len(folds) != len(DEFECT_LEVELS):
        raise ValueError(f"Expected exactly five LODO folds in {COMBINED_SPLIT_PATH}.")

    metadata_index = metadata.set_index("specimen_id", drop=False)
    path_cache: dict[str, str] = {}
    validated: dict[str, dict[str, Any]] = {}
    test_ids_all: list[str] = []
    test_bases_all: list[str] = []
    validation_levels_by_coating = {coating: [] for coating in COATINGS}
    fold_summaries = []

    for fold_index, held_out_level in enumerate(DEFECT_LEVELS):
        fold = folds[fold_index]
        if not isinstance(fold, dict) or int(fold.get("fold", -1)) != fold_index:
            raise ValueError(f"LODO fold {fold_index + 1}: invalid zero-based fold index.")
        base_sets: dict[str, set[str]] = {}
        id_sets: dict[str, set[str]] = {}
        image_counts: dict[str, int] = {}
        bg_counts: dict[str, int] = {}
        normalized_fold = dict(fold)
        for part in ("train", "val", "test"):
            section = fold.get(part)
            if not isinstance(section, dict):
                raise ValueError(f"LODO fold {fold_index + 1}: missing {part} section.")
            for key in ("base_ids", "specimens", "images", "masks"):
                if not isinstance(section.get(key), list):
                    raise ValueError(f"LODO fold {fold_index + 1}/{part}: {key} must be a list.")
            ids = [str(x).strip() for x in section["specimens"]]
            images = [str(x).strip() for x in section["images"]]
            masks = [str(x).strip() for x in section["masks"]]
            bases = [str(x).strip() for x in section["base_ids"]]
            if not ids or not (len(ids) == len(images) == len(masks)):
                raise ValueError(f"LODO fold {fold_index + 1}/{part}: image-level arrays are empty or misaligned.")
            if len(ids) != len(set(ids)) or len({basename(x) for x in images}) != len(images) or len({basename(x) for x in masks}) != len(masks):
                raise ValueError(f"LODO fold {fold_index + 1}/{part}: duplicate IDs or file basenames.")
            if len(bases) != len(set(bases)):
                raise ValueError(f"LODO fold {fold_index + 1}/{part}: duplicate base IDs.")
            derived_bases = {get_base_id(value) for value in ids}
            if derived_bases != set(bases) or len(derived_bases) != EXPECTED_BASE_COUNTS[part]:
                raise ValueError(f"LODO fold {fold_index + 1}/{part}: base IDs do not match the expected specimen allocation.")

            rows = metadata_index.loc[ids].reset_index(drop=True)
            resolved_images, resolved_masks = [], []
            for specimen_id, image_value, mask_value, (_, row) in zip(ids, images, masks, rows.iterrows()):
                if basename(image_value) != basename(row["image_path"]):
                    raise ValueError(f"LODO fold {fold_index + 1}/{part}: image path mismatch for {specimen_id}.")
                if basename(mask_value) != basename(row["mask_path"]):
                    raise ValueError(f"LODO fold {fold_index + 1}/{part}: mask path mismatch for {specimen_id}.")
                split_image = resolve_dataset_file(image_value, f"image {specimen_id}", path_cache)
                metadata_image = resolve_dataset_file(row["image_path"], f"metadata image {specimen_id}", path_cache)
                split_mask = resolve_dataset_file(mask_value, f"mask {specimen_id}", path_cache)
                metadata_mask = resolve_dataset_file(row["mask_path"], f"metadata mask {specimen_id}", path_cache)
                if not Path(split_image).samefile(metadata_image) or not Path(split_mask).samefile(metadata_mask):
                    raise ValueError(f"LODO fold {fold_index + 1}/{part}: JSON and metadata paths resolve differently for {specimen_id}.")
                resolved_images.append(split_image)
                resolved_masks.append(split_mask)

            bg_count = sum(is_background_id(value) for value in ids)
            if bg_count != EXPECTED_BACKGROUND_COUNTS[part]:
                raise ValueError(f"LODO fold {fold_index + 1}/{part}: expected 4 background control IDs, found {bg_count}.")
            bg_bases = {get_base_id(value) for value in ids if is_background_id(value)}
            if bg_bases != derived_bases:
                raise ValueError(f"LODO fold {fold_index + 1}/{part}: background IDs do not map one-to-one to physical specimens.")

            section_normalized = dict(section)
            section_normalized.update({"base_ids": sorted(derived_bases), "specimens": ids,
                                       "images": resolved_images, "masks": resolved_masks})
            normalized_fold[part] = section_normalized
            base_sets[part] = derived_bases
            id_sets[part] = set(ids)
            image_counts[part] = len(ids)
            bg_counts[part] = int(bg_count)

        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            if base_sets[left] & base_sets[right] or id_sets[left] & id_sets[right]:
                raise ValueError(f"LODO fold {fold_index + 1}: data leakage between {left} and {right}.")
        if set.union(*base_sets.values()) != set(metadata["base_id"].unique()):
            raise ValueError(f"LODO fold {fold_index + 1}: train/val/test do not partition all 20 physical specimens.")
        if set.union(*id_sets.values()) != set(metadata["specimen_id"].tolist()):
            raise ValueError(f"LODO fold {fold_index + 1}: train/val/test do not partition all metadata image IDs.")
        if sum(image_counts.values()) != EXPECTED_TOTAL_IMAGES:
            raise ValueError(f"LODO fold {fold_index + 1}: expected 526 images, found {sum(image_counts.values())}.")

        expected_test_bases = {f"{coating}-{held_out_level}" for coating in COATINGS}
        if base_sets["test"] != expected_test_bases:
            raise ValueError(f"LODO fold {fold_index + 1}: test specimens do not match held-out level {held_out_level}.")
        train_per_coating = {coating: sum(split_base_id(x)[0] == coating for x in base_sets["train"]) for coating in COATINGS}
        val_per_coating = {coating: sum(split_base_id(x)[0] == coating for x in base_sets["val"]) for coating in COATINGS}
        test_per_coating = {coating: sum(split_base_id(x)[0] == coating for x in base_sets["test"]) for coating in COATINGS}
        if train_per_coating != {x: 3 for x in COATINGS} or val_per_coating != {x: 1 for x in COATINGS} or test_per_coating != {x: 1 for x in COATINGS}:
            raise ValueError(f"LODO fold {fold_index + 1}: coating balance is incorrect.")
        val_levels = {split_base_id(x)[1] for x in base_sets["val"]}
        if val_levels != set(DEFECT_LEVELS) - {held_out_level}:
            raise ValueError(f"LODO fold {fold_index + 1}: validation does not cover the four non-held-out levels.")
        if any(split_base_id(x)[1] == held_out_level for x in base_sets["train"] | base_sets["val"]):
            raise ValueError(f"LODO fold {fold_index + 1}: held-out defect level leaked into train/validation.")

        test_ids = sorted(id_sets["test"])
        test_bases = sorted(base_sets["test"])
        test_ids_all.extend(test_ids)
        test_bases_all.extend(test_bases)
        for base_id in base_sets["val"]:
            coating, val_level = split_base_id(base_id)
            validation_levels_by_coating[coating].append(val_level)
        validated[held_out_level] = {
            "fold_index": fold_index, "held_out_defect_level": held_out_level,
            "fold": normalized_fold, "image_counts": image_counts,
            "base_counts": {part: len(base_sets[part]) for part in ("train", "val", "test")},
            "background_counts": bg_counts,
            "base_ids": {part: sorted(base_sets[part]) for part in ("train", "val", "test")},
            "test_image_ids": test_ids, "test_base_ids": test_bases,
        }
        fold_summaries.append({
            "fold": fold_index + 1, "held_out_defect_level": held_out_level,
            "image_counts": image_counts, "base_counts": {part: len(base_sets[part]) for part in ("train", "val", "test")},
            "background_counts": bg_counts, "test_base_ids": test_bases,
        })

    if len(test_ids_all) != EXPECTED_TOTAL_IMAGES or len(set(test_ids_all)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError("The five LODO test sets must partition all 526 image IDs exactly once.")
    if set(test_ids_all) != set(metadata["specimen_id"].tolist()):
        raise ValueError("LODO test IDs do not match metadata image IDs.")
    if len(test_bases_all) != EXPECTED_PHYSICAL_SPECIMENS or len(set(test_bases_all)) != EXPECTED_PHYSICAL_SPECIMENS:
        raise ValueError("The five LODO test sets must contain all 20 physical specimens exactly once.")
    for coating, levels in validation_levels_by_coating.items():
        if len(levels) != len(DEFECT_LEVELS) or set(levels) != set(DEFECT_LEVELS):
            raise ValueError(f"Validation selection is not balanced for {coating}: {levels}.")

    summary = {
        "total_images": EXPECTED_TOTAL_IMAGES, "physical_specimens": EXPECTED_PHYSICAL_SPECIMENS,
        "test_images_across_folds": len(test_ids_all), "test_images_unique_across_folds": len(set(test_ids_all)),
        "validation_defect_levels_by_coating": validation_levels_by_coating, "folds": fold_summaries,
    }
    return validated, summary


def safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def calculate_image_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, Any]:
    if prediction.ndim != 2 or target.ndim != 2 or prediction.shape != target.shape:
        raise ValueError(f"Expected equal 2D maps, got {tuple(prediction.shape)} and {tuple(target.shape)}.")
    pred = prediction == 1
    gt = target == 1
    tp = int((pred & gt).sum().item())
    fp = int((pred & ~gt).sum().item())
    fn = int((~pred & gt).sum().item())
    tn = int((~pred & ~gt).sum().item())
    n_pixels = int(target.numel())
    if n_pixels <= 0:
        raise ValueError("Encountered a mask with zero pixels.")
    has_corrosion = (tp + fn) > 0
    gt_coverage = 100.0 * (tp + fn) / n_pixels
    pred_coverage = 100.0 * (tp + fp) / n_pixels
    coverage_error = pred_coverage - gt_coverage
    eps = 1e-7
    if has_corrosion:
        dice = 2.0 * tp / (2.0 * tp + fp + fn + eps)
        iou = tp / (tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
    else:
        dice = iou = precision = recall = float("nan")
    return {
        "image_type": "corrosion" if has_corrosion else "background_only",
        "dice": float(dice), "iou": float(iou), "precision": float(precision), "recall": float(recall),
        "pixel_accuracy": float((tp + tn) / n_pixels),
        "gt_coverage_pct": float(gt_coverage), "pred_coverage_pct": float(pred_coverage),
        "coverage_error_pp": float(coverage_error),
        "absolute_coverage_error_pp": float(abs(coverage_error)),
        "ground_truth_corrosion_pixels": int(tp + fn), "predicted_corrosion_pixels": int(tp + fp),
        "intersection_pixels": int(tp), "false_positive_pixels": int(fp),
        "false_negative_pixels": int(fn), "true_negative_pixels": int(tn),
        "clean_image_false_positive": bool((not has_corrosion) and (tp + fp) > 0),
    }


def mean_sample_sd(values: list[float]) -> tuple[float | None, float | None]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None, None
    return float(array.mean()), float(array.std(ddof=1)) if array.size > 1 else 0.0


def load_model_for_checkpoint(
    held_out_level: str, fold_index: int, checkpoint_path: Path,
    validated_fold: dict[str, Any], device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = safe_torch_load(checkpoint_path)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict) or not checkpoint["model"]:
        raise KeyError(f"Checkpoint does not contain a non-empty model state_dict: {checkpoint_path}")
    require_native_checkpoint(checkpoint, checkpoint_path)

    if checkpoint.get("protocol") != EXPECTED_PROTOCOL:
        raise ValueError(f"Expected checkpoint protocol={EXPECTED_PROTOCOL!r}, found {checkpoint.get('protocol')!r}.")
    if str(checkpoint.get("held_out_defect_level", "")) != held_out_level:
        raise ValueError(
            f"Held-out defect-level mismatch: requested {held_out_level!r}, "
            f"checkpoint has {checkpoint.get('held_out_defect_level')!r}."
        )
    if int(checkpoint.get("fold_index", -1)) != fold_index or int(checkpoint.get("fold", -1)) != fold_index + 1:
        raise ValueError(
            f"Checkpoint fold mismatch: expected index/number {fold_index}/{fold_index + 1}, "
            f"found {checkpoint.get('fold_index')}/{checkpoint.get('fold')}."
        )
    if int(checkpoint.get("num_semantic_classes", -1)) != 2:
        raise ValueError(f"Expected two semantic classes, found {checkpoint.get('num_semantic_classes')!r}.")
    if checkpoint.get("checkpoint_selection") != EXPECTED_CHECKPOINT_SELECTION:
        raise ValueError(
            f"Checkpoint-selection rule mismatch: expected {EXPECTED_CHECKPOINT_SELECTION!r}, "
            f"found {checkpoint.get('checkpoint_selection')!r}."
        )

    for checkpoint_key, split_key in (
        ("train_base_ids", "train"), ("val_base_ids", "val"), ("test_base_ids", "test"),
    ):
        observed = set(checkpoint.get(checkpoint_key, []))
        expected = set(validated_fold["base_ids"][split_key])
        if observed != expected:
            raise ValueError(
                f"Checkpoint {checkpoint_key} do not match LODO split. "
                f"Checkpoint={sorted(observed)}, split={sorted(expected)}."
            )

    model_cfg = MODEL_CONFIGS["mask2former"]
    configured_model_name = str(model_cfg.get("model_name", "facebook/mask2former-swin-tiny-coco-panoptic"))
    checkpoint_model_name = str(checkpoint.get("model_name", ""))
    if checkpoint_model_name != configured_model_name:
        raise ValueError(
            f"Model name mismatch: config={configured_model_name!r}, checkpoint={checkpoint_model_name!r}."
        )
    epoch = int(checkpoint.get("epoch", -1))
    best_val_loss = float(checkpoint.get("best_val_loss", float("nan")))
    best_val_dice = float(checkpoint.get("best_val_dice", float("nan")))
    if epoch < 1 or not math.isfinite(best_val_loss) or not math.isfinite(best_val_dice):
        raise ValueError("Checkpoint contains invalid epoch/validation metrics.")

    local_files_only = bool(model_cfg.get("local_files_only", True))
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        configured_model_name, num_labels=2, ignore_mismatched_sizes=True,
        local_files_only=local_files_only,
    )
    state_dict = checkpoint["model"]
    if all(str(key).startswith("module.") for key in state_dict):
        raise ValueError("Checkpoint state_dict unexpectedly contains DDP 'module.' prefixes.")
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    checkpoint_info = {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_protocol": checkpoint["protocol"],
        "checkpoint_held_out_defect_level": held_out_level,
        "checkpoint_fold_index_zero_based": fold_index,
        "checkpoint_fold_number": fold_index + 1,
        "checkpoint_epoch": epoch,
        "checkpoint_best_val_loss": best_val_loss,
        "checkpoint_best_val_dice_corrosion_only": best_val_dice,
        "checkpoint_selection": checkpoint["checkpoint_selection"],
        "checkpoint_training_objective": checkpoint["training_objective"],
        "checkpoint_model_name": configured_model_name,
        "checkpoint_seed": int(checkpoint["seed"]) if checkpoint.get("seed") is not None else None,
        "checkpoint_world_size": int(checkpoint["world_size"]) if checkpoint.get("world_size") is not None else None,
        "checkpoint_per_gpu_batch_size": int(checkpoint["per_gpu_batch_size"]) if checkpoint.get("per_gpu_batch_size") is not None else None,
        "checkpoint_learning_rate": float(checkpoint["learning_rate"]) if checkpoint.get("learning_rate") is not None else None,
        "checkpoint_weight_decay": float(checkpoint["weight_decay"]) if checkpoint.get("weight_decay") is not None else None,
        "checkpoint_validation_sampler_padding": int(checkpoint.get("validation_sampler_padding", 0)),
    }
    print(
        f"Checkpoint verified: LODO level={held_out_level} | epoch={epoch} | "
        f"best_val_loss={best_val_loss:.6f} | model={configured_model_name}"
    )
    return model, checkpoint_info


def evaluate_one_fold(
    held_out_level: str, validated_fold: dict[str, Any], checkpoint_dir: Path,
    device: torch.device, metadata: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    fold_index = int(validated_fold["fold_index"])
    fold_data = validated_fold["fold"]
    test = fold_data["test"]
    checkpoint_path = checkpoint_dir / f"mask2former_lodo_{held_out_level}" / "best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Mask2Former LODO checkpoint not found: {checkpoint_path}")

    ids = [str(value).strip() for value in test["specimens"]]
    metadata_index = metadata.set_index("specimen_id", drop=False)
    test_meta = metadata_index.loc[ids].reset_index(drop=True)
    for index, row in test_meta.iterrows():
        if basename(row["image_path"]) != basename(test["images"][index]):
            raise ValueError(f"LODO {held_out_level}: test image path/order mismatch at row {index}.")
        if basename(row["mask_path"]) != basename(test["masks"][index]):
            raise ValueError(f"LODO {held_out_level}: test mask path/order mismatch at row {index}.")

    dataset = CorrosionDataset(test["images"], test["masks"], transform=get_val_transform())
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    model, checkpoint_info = load_model_for_checkpoint(
        held_out_level, fold_index, checkpoint_path, validated_fold, device,
    )

    rows: list[dict[str, Any]] = []
    sample_index = 0
    with torch.inference_mode():
        for images, masks in tqdm(loader, desc=f"Mask2Former LODO {held_out_level}"):
            images = images.to(device, non_blocking=True)
            masks = prepare_binary_masks(masks.to(device, non_blocking=True))
            outputs = model(pixel_values=images)
            semantic_scores = mask2former_semantic_scores(outputs, target_size=tuple(masks.shape[-2:]))
            predictions = semantic_scores.argmax(dim=1)
            for prediction, target in zip(predictions, masks):
                if sample_index >= len(ids):
                    raise RuntimeError(f"LODO {held_out_level}: evaluator returned extra images.")
                image_id = ids[sample_index]
                metrics = calculate_image_metrics(prediction, target)
                base_id = get_base_id(image_id)
                specimen_coating, specimen_level = split_base_id(base_id)
                rows.append({
                    "fold": fold_index + 1,
                    "held_out_defect_level": held_out_level,
                    "specimen_id": image_id,
                    "base_id": base_id,
                    "coating": specimen_coating,
                    "specimen_defect_level": specimen_level,
                    "image_path": str(test["images"][sample_index]),
                    "mask_path": str(test["masks"][sample_index]),
                    **metrics,
                })
                sample_index += 1
    if sample_index != len(ids):
        raise RuntimeError(f"LODO {held_out_level}: evaluated {sample_index} images, expected {len(ids)}.")

    per_image = pd.DataFrame(rows)
    corrosion = per_image[per_image["image_type"] == "corrosion"]
    background = per_image[per_image["image_type"] == "background_only"]
    if corrosion.empty or len(corrosion) + len(background) != len(test["images"]):
        raise RuntimeError(f"LODO {held_out_level}: invalid GT-derived evaluation population.")

    result: dict[str, Any] = {
        "fold": fold_index + 1,
        "fold_index_zero_based": fold_index,
        "held_out_defect_level": held_out_level,
        **checkpoint_info,
        "n_total": int(len(per_image)),
        "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
        "dice_corroded_image_mean_pct": float(corrosion["dice"].mean() * 100.0),
        "iou_corroded_image_mean_pct": float(corrosion["iou"].mean() * 100.0),
        "precision_corroded_image_mean_pct": float(corrosion["precision"].mean() * 100.0),
        "recall_corroded_image_mean_pct": float(corrosion["recall"].mean() * 100.0),
        "coverage_mae_all_image_mean_pp": float(per_image["absolute_coverage_error_pp"].mean()),
        "coverage_bias_all_image_mean_pp": float(per_image["coverage_error_pp"].mean()),
        "gt_coverage_min_corrosion_images_pct": float(corrosion["gt_coverage_pct"].min()),
        "gt_coverage_median_corrosion_images_pct": float(corrosion["gt_coverage_pct"].median()),
        "gt_coverage_max_corrosion_images_pct": float(corrosion["gt_coverage_pct"].max()),
        "clean_image_false_positives": int(background["clean_image_false_positive"].sum()),
    }
    print(f"\n--- Mask2Former LODO | held-out level {held_out_level} ---")
    print(f"Images: {result['n_total']} total | {result['n_corroded']} corrosion | {result['n_background']} background-only")
    for metric in ("dice", "iou", "precision", "recall"):
        print(f"{metric.capitalize():<12}: {result[f'{metric}_corroded_image_mean_pct']:.2f}%")
    print(f"Coverage MAE : {result['coverage_mae_all_image_mean_pp']:.4f} pp")
    print(f"Coverage bias: {result['coverage_bias_all_image_mean_pp']:+.4f} pp")
    print(f"Background-only images with any FP: {result['clean_image_false_positives']}/{len(background)}")
    return result, per_image


def build_overall_summary(
    fold_results: list[dict[str, Any]], all_per_image: pd.DataFrame, selected_levels: list[str],
) -> dict[str, Any]:
    corrosion = all_per_image[all_per_image["image_type"] == "corrosion"]
    background = all_per_image[all_per_image["image_type"] == "background_only"]
    complete = set(selected_levels) == set(DEFECT_LEVELS) and len(fold_results) == len(DEFECT_LEVELS)
    overall: dict[str, Any] = {
        "protocol": "LODO", "n_folds_expected": len(DEFECT_LEVELS),
        "n_folds_evaluated": len(fold_results), "complete_5fold_lodo": bool(complete),
        "evaluated_defect_levels": list(selected_levels),
        "missing_defect_levels": [level for level in DEFECT_LEVELS if level not in selected_levels],
        "n_total": int(len(all_per_image)), "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
        "macro_sd_interpretation": (
            "Sample standard deviation across the five held-out defect-level fold means; "
            "this is not repeated-seed training variability."
        ),
    }
    for metric in ("dice", "iou", "precision", "recall"):
        mean_value, sd_value = mean_sample_sd([row[f"{metric}_corroded_image_mean_pct"] for row in fold_results])
        overall[f"{metric}_macro_mean_across_defect_levels_pct"] = mean_value
        overall[f"{metric}_macro_sd_between_defect_levels_pp"] = sd_value
        overall[f"{metric}_imagewise_mean_corroded_pct"] = float(corrosion[metric].mean() * 100.0) if not corrosion.empty else None
    for metric, field, column in (
        ("coverage_mae", "coverage_mae_all_image_mean_pp", "absolute_coverage_error_pp"),
        ("coverage_bias", "coverage_bias_all_image_mean_pp", "coverage_error_pp"),
    ):
        mean_value, sd_value = mean_sample_sd([row[field] for row in fold_results])
        overall[f"{metric}_macro_mean_across_defect_levels_pp"] = mean_value
        overall[f"{metric}_macro_sd_between_defect_levels_pp"] = sd_value
        overall[f"{metric}_imagewise_mean_all_images_pp"] = float(all_per_image[column].mean()) if not all_per_image.empty else None
    overall["clean_image_false_positives"] = int(background["clean_image_false_positive"].sum()) if not background.empty else 0
    return overall


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate native Mask2Former on five LODO test folds.")
    parser.add_argument("--defect-levels", nargs="+", choices=DEFECT_LEVELS, default=list(DEFECT_LEVELS))
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_levels = list(dict.fromkeys(args.defect_levels))
    if len(selected_levels) != len(args.defect_levels):
        raise ValueError("Duplicate defect levels were supplied.")

    save_root = resolve_output_path(SAVE_DIR)
    checkpoint_dir = resolve_output_path(args.checkpoint_dir) if args.checkpoint_dir else save_root / "mask2former_lodo_native_checked_final"
    output_dir = resolve_output_path(args.output_dir) if args.output_dir else checkpoint_dir / "mask2former_lodo_evaluation"
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"configs.DEVICE={DEVICE!r}, but CUDA is unavailable.")

    metadata, metadata_path = load_metadata()
    validated_splits, split_summary = load_and_validate_splits(metadata)
    print(
        f"LODO preflight passed: metadata={len(metadata)} rows; "
        "five held-out test folds partition all 526 image IDs exactly once."
    )
    print(f"Split JSON: {COMBINED_SPLIT_PATH}")
    print(f"Metadata: {metadata_path}")
    print(f"Checkpoint directory: {checkpoint_dir}")
    print(f"Evaluation output: {output_dir}")
    print(f"Device: {device} | Held-out defect levels: {selected_levels}")

    run_config_path = checkpoint_dir / "mask2former_lodo_native_checked_final_run_config.json"
    if run_config_path.is_file():
        with run_config_path.open("r", encoding="utf-8") as handle:
            run_config = json.load(handle)
        if run_config.get("protocol") != "LODO":
            raise ValueError(f"Run config protocol is not LODO: {run_config.get('protocol')!r}")
        recorded_model = str(run_config.get("model_name", ""))
        configured_model = str(MODEL_CONFIGS["mask2former"].get("model_name", "facebook/mask2former-swin-tiny-coco-panoptic"))
        if recorded_model and recorded_model != configured_model:
            raise ValueError(f"Run config model {recorded_model!r} does not match configs model {configured_model!r}.")
        recorded_augmentation = run_config.get("augmentation_config")
        current_augmentation = getattr(augmentation_module, "AUGMENTATION_CONFIG", None)
        if recorded_augmentation is not None and current_augmentation is not None:
            if json.dumps(recorded_augmentation, sort_keys=True) != json.dumps(current_augmentation, sort_keys=True):
                raise ValueError(
                    "The current shared_utils augmentation configuration differs from the "
                    "configuration recorded during LODO training. Use the same validation/test transform."
                )
    else:
        print("Warning: LODO run-config manifest not found; checkpoint-level checks will be used.")

    checkpoint_paths = {
        level: checkpoint_dir / f"mask2former_lodo_{level}" / "best.pth"
        for level in selected_levels
    }
    missing = [str(path) for path in checkpoint_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Mask2Former LODO checkpoint(s):\n" + "\n".join(missing))

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    per_image_frames: list[pd.DataFrame] = []
    for level in DEFECT_LEVELS:
        if level not in selected_levels:
            continue
        result, per_image = evaluate_one_fold(level, validated_splits[level], checkpoint_dir, device, metadata)
        results.append(result)
        per_image_frames.append(per_image)
        fold_dir = output_dir / f"lodo_{level}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        per_image.to_csv(fold_dir / "eval_per_image.csv", index=False)
        with (fold_dir / "eval_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)

    all_per_image = pd.concat(per_image_frames, ignore_index=True)
    if all_per_image["specimen_id"].duplicated().any():
        duplicates = all_per_image.loc[all_per_image["specimen_id"].duplicated(), "specimen_id"].tolist()
        raise RuntimeError(f"Duplicate image IDs across evaluated LODO folds: {duplicates[:10]}.")
    overall = build_overall_summary(results, all_per_image, selected_levels)

    if overall["complete_5fold_lodo"]:
        observed = {
            "total": int(len(all_per_image)),
            "corrosion": int((all_per_image["image_type"] == "corrosion").sum()),
            "background_only": int((all_per_image["image_type"] == "background_only").sum()),
        }
        expected = {"total": EXPECTED_TOTAL_IMAGES, "corrosion": EXPECTED_CORROSION_IMAGES, "background_only": EXPECTED_BACKGROUND_IMAGES}
        if observed != expected:
            raise RuntimeError(f"Completed LODO evaluation counts mismatch: expected {expected}, observed {observed}.")

    all_csv = output_dir / "eval_per_image_all_lodo_folds.csv"
    fold_csv = output_dir / "eval_fold_summary.csv"
    summary_json = output_dir / "eval_summary.json"
    all_per_image.to_csv(all_csv, index=False)
    pd.DataFrame(results).to_csv(fold_csv, index=False)
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump({"overall": overall, "fold_results": results, "split_summary": split_summary},
                  handle, indent=2, ensure_ascii=False, allow_nan=False)

    print("\n" + "=" * 78)
    print("Mask2Former – LODO SUMMARY")
    print("=" * 78)
    print(f"Folds evaluated: {len(results)}/{len(DEFECT_LEVELS)} | Complete: {overall['complete_5fold_lodo']}")
    print(f"Images: {overall['n_total']} total | {overall['n_corroded']} corrosion | {overall['n_background']} background-only")
    print("\nMacro mean ± sample SD across held-out defect levels (%), corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        mean_value = overall[f"{metric}_macro_mean_across_defect_levels_pct"]
        sd_value = overall[f"{metric}_macro_sd_between_defect_levels_pp"]
        if mean_value is not None:
            print(f"  {metric.capitalize():<10}: {mean_value:.2f} ± {sd_value:.2f}%")
    print("\nImage-wise mean (%), corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        value = overall[f"{metric}_imagewise_mean_corroded_pct"]
        if value is not None:
            print(f"  {metric.capitalize():<10}: {value:.2f}%")
    print("\nCoverage metrics (all evaluated images):")
    for metric in ("coverage_mae", "coverage_bias"):
        mean_value = overall[f"{metric}_macro_mean_across_defect_levels_pp"]
        sd_value = overall[f"{metric}_macro_sd_between_defect_levels_pp"]
        imagewise = overall[f"{metric}_imagewise_mean_all_images_pp"]
        if mean_value is not None:
            mean_text = f"{mean_value:+.4f}" if metric == "coverage_bias" else f"{mean_value:.4f}"
            print(f"  {metric}: {mean_text} ± {sd_value:.4f} pp (macro); image-wise={imagewise:+.4f} pp")
    print(f"Background-only images with any FP: {overall['clean_image_false_positives']}")
    print("\nSaved outputs:")
    print(f"  Per-image CSV: {all_csv}")
    print(f"  Fold summary CSV: {fold_csv}")
    print(f"  Overall summary JSON: {summary_json}")


if __name__ == "__main__":
    main()
