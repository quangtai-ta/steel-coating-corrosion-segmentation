"""Evaluate DeepLabV3+ checkpoints on the five LODO test folds.

The evaluator follows the supplied DeepLabV3+ CV/LOCO metric policy:
- Dice, IoU, precision and recall: per-image values on corrosion-containing
  test images only; empty-GT images receive NaN for these metrics.
- Coverage MAE and signed coverage bias: calculated directly from predicted
  and ground-truth binary masks on every test image, including background-only
  images. Units are percentage points (pp).
- rust_percentage is not read or used.

For the overall LODO result, both are reported:
1. image-wise mean over all evaluated test images (corrosion-only for overlap
   metrics, all images for coverage metrics); and
2. macro mean +/- sample SD between held-out defect-level fold means.
The latter SD describes variation among the five held-out defect-level folds,
not random-seed variability.

Examples:
    python eval_deeplabv3plus_lodo_checked_final.py
    python eval_deeplabv3plus_lodo_checked_final.py --defect-levels 0.03 0.1
    python eval_deeplabv3plus_lodo_checked_final.py --checkpoint-dir path/to/checkpoints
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
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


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
from shared_utils.augmentation import get_val_transform  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402


COATINGS = ("1F", "2U", "3S", "4C")
DEFECT_LEVELS = ("0.03", "0.1", "0.3", "1", "3")
PARTS = ("train", "val", "test")
EXPECTED_TOTAL_IMAGES = 526
EXPECTED_CORROSION_IMAGES = 506
EXPECTED_BACKGROUND_IMAGES = 20
EXPECTED_BASE_SPECIMENS = 20
EXPECTED_BASE_COUNTS = {"train": 12, "val": 4, "test": 4}
EXPECTED_BACKGROUND_COUNTS = {"train": 12, "val": 4, "test": 4}
DATASET_DIR = BASE_DIR / "dataset"
SPLIT_DIR = DATASET_DIR / "lodo_splits"
COMBINED_SPLIT_PATH = SPLIT_DIR / "lodo_splits.json"
DEFAULT_CHECKPOINT_DIR = Path(SAVE_DIR) / "deeplabv3plus_lodo_checked_final"
DEFAULT_OUTPUT_DIR = Path(SAVE_DIR) / "deeplabv3plus_lodo_evaluation_checked_final"
BACKGROUND_SUFFIX_TO_LEVEL = {"A": "0.03", "B": "0.1", "C": "0.3", "D": "1", "E": "3"}
BACKGROUND_PATTERN = re.compile(r"^(1F|2U|3S|4C)-0-0-([A-E])$")
EXPECTED_CHECKPOINT_SELECTION = "lowest_sample_weighted_validation_cross_entropy_all_images"


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


def resolve_config_file(value: Any, label: str) -> Path:
    path = Path(str(value)).expanduser()
    candidates = (path,) if path.is_absolute() else (Path.cwd() / path, BASE_DIR / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find {label} {str(value)!r}. Checked: "
        + "; ".join(str(candidate) for candidate in candidates)
    )


def resolve_data_file(value: Any, label: str, cache: dict[str, str]) -> str:
    raw = str(value).strip()
    if not raw:
        raise ValueError(f"Empty path found for {label}.")
    if raw in cache:
        return cache[raw]
    path = Path(raw).expanduser()
    candidates = (path,) if path.is_absolute() else (
        DATASET_DIR / path,
        BASE_DIR / path,
        Path.cwd() / path,
    )
    for candidate in candidates:
        if candidate.is_file():
            resolved = str(candidate.resolve())
            cache[raw] = resolved
            return resolved
    raise FileNotFoundError(
        f"Missing {label}: {raw!r}. Checked: "
        + "; ".join(str(candidate) for candidate in candidates)
    )


def basename(value: Any) -> str:
    return str(value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def normalize_id(value: Any) -> str:
    name = str(value).strip().replace("\\", "/").split("/")[-1]
    for extension in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        if name.lower().endswith(extension):
            return name[:-len(extension)]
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
    pieces = str(base_id).split("-", 1)
    if len(pieces) != 2:
        raise ValueError(f"Invalid physical base_id: {base_id!r}")
    return pieces[0], pieces[1]


def load_metadata() -> tuple[pd.DataFrame, Path]:
    metadata_path = resolve_config_file(METADATA_PATH, "metadata.csv")
    metadata = pd.read_csv(metadata_path)
    required = {"specimen_id", "image_path", "mask_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing required columns: {sorted(missing)}")
    if len(metadata) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"Expected {EXPECTED_TOTAL_IMAGES} metadata rows, found {len(metadata)}.")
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
    metadata["is_background"] = metadata["specimen_id"].map(is_background_id)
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
            for base_id, is_background in zip(metadata["base_id"], metadata["is_background"])
        ], dtype=float)
        mismatch = (~np.isfinite(observed_levels)) | (~np.isclose(observed_levels, expected_levels, rtol=0.0, atol=1e-9))
        if mismatch.any():
            examples = metadata.loc[mismatch, ["specimen_id", "defect_level"]].head(10)
            raise ValueError("metadata defect_level disagrees with specimen_id/background coding:\n" + examples.to_string(index=False))
    expected_bases = {f"{coating}-{level}" for coating in COATINGS for level in DEFECT_LEVELS}
    if set(metadata["base_id"].unique()) != expected_bases:
        raise ValueError("metadata.csv does not identify the expected 20 physical specimens.")
    n_background = int(metadata["is_background"].sum())
    if n_background != EXPECTED_BACKGROUND_IMAGES or len(metadata) - n_background != EXPECTED_CORROSION_IMAGES:
        raise ValueError(
            f"Expected 506 corrosion + 20 background images; observed "
            f"{len(metadata) - n_background} + {n_background}."
        )
    background_counts = metadata.loc[metadata["is_background"]].groupby("base_id").size()
    if set(background_counts.index) != expected_bases or not (background_counts == 1).all():
        raise ValueError("Each physical specimen must map to exactly one background-only image.")
    return metadata, metadata_path


def ordered_metadata_rows(
    metadata_index: pd.DataFrame, section: dict[str, Any], label: str
) -> pd.DataFrame:
    ids = [str(value).strip() for value in section.get("specimens", [])]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{label}: specimen IDs are empty or duplicated.")
    missing = [value for value in ids if value not in metadata_index.index]
    if missing:
        raise ValueError(f"{label}: IDs missing from metadata.csv: {missing[:10]}")
    rows = metadata_index.loc[ids].reset_index(drop=True)
    for split_key, column in (("images", "image_path"), ("masks", "mask_path")):
        values = section.get(split_key)
        if not isinstance(values, list) or len(values) != len(rows):
            raise ValueError(f"{label}: {split_key} must be aligned with specimens.")
        for specimen_id, split_path, metadata_path in zip(ids, values, rows[column].tolist()):
            if basename(split_path) != basename(metadata_path):
                raise ValueError(f"{label}: {split_key} mismatch for {specimen_id}.")
    return rows


def validate_one_fold(
    fold: dict[str, Any], fold_index: int, held_out_level: str,
    metadata: pd.DataFrame, metadata_index: pd.DataFrame, path_cache: dict[str, str],
) -> dict[str, Any]:
    label = f"LODO fold {fold_index + 1} (held-out {held_out_level})"
    if not isinstance(fold, dict) or int(fold.get("fold", -1)) != fold_index:
        raise ValueError(f"{label}: incorrect zero-based fold field.")

    base_sets: dict[str, set[str]] = {}
    id_sets: dict[str, set[str]] = {}
    image_counts: dict[str, int] = {}
    background_counts: dict[str, int] = {}
    normalized_fold = dict(fold)

    for part in PARTS:
        section = fold.get(part)
        if not isinstance(section, dict):
            raise ValueError(f"{label}: missing {part} section.")
        for key in ("base_ids", "specimens", "images", "masks"):
            if not isinstance(section.get(key), list):
                raise ValueError(f"{label}/{part}: {key} must be a list.")
        ids = [str(value).strip() for value in section["specimens"]]
        images = [str(value).strip() for value in section["images"]]
        masks = [str(value).strip() for value in section["masks"]]
        declared_bases = [str(value).strip() for value in section["base_ids"]]
        if not ids or not (len(ids) == len(images) == len(masks)):
            raise ValueError(f"{label}/{part}: empty or misaligned image arrays.")
        if len(ids) != len(set(ids)) or len({basename(x) for x in images}) != len(images) or len({basename(x) for x in masks}) != len(masks):
            raise ValueError(f"{label}/{part}: duplicate specimen IDs or image/mask basenames.")
        if len(declared_bases) != len(set(declared_bases)):
            raise ValueError(f"{label}/{part}: duplicate base_ids.")
        derived = {get_base_id(value) for value in ids}
        if derived != set(declared_bases):
            raise ValueError(f"{label}/{part}: base_ids do not match image-level specimen IDs.")
        if len(derived) != EXPECTED_BASE_COUNTS[part]:
            raise ValueError(f"{label}/{part}: expected {EXPECTED_BASE_COUNTS[part]} physical specimens, found {len(derived)}.")

        rows = ordered_metadata_rows(metadata_index, section, f"{label}/{part}")
        resolved_images: list[str] = []
        resolved_masks: list[str] = []
        for specimen_id, image_value, mask_value, (_, row) in zip(ids, images, masks, rows.iterrows()):
            split_image = resolve_data_file(image_value, f"{label} image {specimen_id}", path_cache)
            metadata_image = resolve_data_file(row["image_path"], f"metadata image {specimen_id}", path_cache)
            split_mask = resolve_data_file(mask_value, f"{label} mask {specimen_id}", path_cache)
            metadata_mask = resolve_data_file(row["mask_path"], f"metadata mask {specimen_id}", path_cache)
            if not (Path(split_image).samefile(Path(metadata_image)) and Path(split_mask).samefile(Path(metadata_mask))):
                raise ValueError(f"{label}/{part}: path mismatch for {specimen_id}.")
            resolved_images.append(split_image)
            resolved_masks.append(split_mask)

        clean_ids = [value for value in ids if is_background_id(value)]
        if len(clean_ids) != EXPECTED_BACKGROUND_COUNTS[part]:
            raise ValueError(f"{label}/{part}: expected four/partition-matched background images, found {len(clean_ids)}.")
        if {get_base_id(value) for value in clean_ids} != derived:
            raise ValueError(f"{label}/{part}: background-only images do not map one-to-one to base_ids.")
        base_sets[part] = derived
        id_sets[part] = set(ids)
        image_counts[part] = len(ids)
        background_counts[part] = len(clean_ids)
        normalized_section = dict(section)
        normalized_section.update({"base_ids": sorted(derived), "specimens": ids, "images": resolved_images, "masks": resolved_masks})
        normalized_fold[part] = normalized_section

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if base_sets[left] & base_sets[right] or id_sets[left] & id_sets[right]:
            raise ValueError(f"{label}: leakage between {left} and {right}.")
    if set.union(*base_sets.values()) != set(metadata["base_id"].unique()) or set.union(*id_sets.values()) != set(metadata["specimen_id"]):
        raise ValueError(f"{label}: train/val/test do not partition metadata.")
    if sum(image_counts.values()) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{label}: expected 526 images across partitions.")

    expected_test = {f"{coating}-{held_out_level}" for coating in COATINGS}
    if base_sets["test"] != expected_test:
        raise ValueError(f"{label}: test bases do not match held-out defect level.")
    train_per_coating = {coating: 0 for coating in COATINGS}
    val_per_coating = {coating: 0 for coating in COATINGS}
    for base in base_sets["train"]:
        train_per_coating[split_base_id(base)[0]] += 1
    for base in base_sets["val"]:
        val_per_coating[split_base_id(base)[0]] += 1
    if any(value != 3 for value in train_per_coating.values()) or any(value != 1 for value in val_per_coating.values()):
        raise ValueError(f"{label}: train/validation coating allocation is incorrect.")
    val_levels = {split_base_id(base)[1] for base in base_sets["val"]}
    if val_levels != set(DEFECT_LEVELS) - {held_out_level}:
        raise ValueError(f"{label}: validation does not cover the four non-held-out levels.")
    if any(split_base_id(base)[1] == held_out_level for base in base_sets["train"] | base_sets["val"]):
        raise ValueError(f"{label}: held-out level leaked into train or validation.")

    return {
        "fold_index": fold_index,
        "fold_number": fold_index + 1,
        "held_out_defect_level": held_out_level,
        "fold": normalized_fold,
        "image_counts": image_counts,
        "base_counts": {part: len(base_sets[part]) for part in PARTS},
        "background_counts": background_counts,
        "base_ids": {part: sorted(base_sets[part]) for part in PARTS},
    }


def validate_all_lodo_splits() -> tuple[dict[str, dict[str, Any]], pd.DataFrame, Path, dict[str, Any]]:
    metadata, metadata_path = load_metadata()
    if not COMBINED_SPLIT_PATH.is_file():
        raise FileNotFoundError(f"LODO split JSON not found: {COMBINED_SPLIT_PATH}. Run create_lodo_splits.py first.")
    with COMBINED_SPLIT_PATH.open("r", encoding="utf-8") as handle:
        folds = json.load(handle)
    if not isinstance(folds, list) or len(folds) != len(DEFECT_LEVELS):
        raise ValueError(f"Expected exactly five folds in {COMBINED_SPLIT_PATH}.")

    metadata_index = metadata.set_index("specimen_id", drop=False)
    cache: dict[str, str] = {}
    validated: dict[str, dict[str, Any]] = {}
    all_test_ids: list[str] = []
    all_test_bases: list[str] = []
    validation_levels_by_coating = {coating: [] for coating in COATINGS}
    fold_audit: list[dict[str, Any]] = []
    for index, level in enumerate(DEFECT_LEVELS):
        item = validate_one_fold(folds[index], index, level, metadata, metadata_index, cache)
        validated[level] = item
        all_test_ids.extend(item["fold"]["test"]["specimens"])
        all_test_bases.extend(item["base_ids"]["test"])
        for base in item["base_ids"]["val"]:
            coating, val_level = split_base_id(base)
            validation_levels_by_coating[coating].append(val_level)
        fold_audit.append({
            "fold": index + 1,
            "held_out_defect_level": level,
            "image_counts": item["image_counts"],
            "base_counts": item["base_counts"],
            "background_counts": item["background_counts"],
            "train_base_ids": item["base_ids"]["train"],
            "val_base_ids": item["base_ids"]["val"],
            "test_base_ids": item["base_ids"]["test"],
        })
    if len(all_test_ids) != EXPECTED_TOTAL_IMAGES or set(all_test_ids) != set(metadata["specimen_id"]):
        raise ValueError("The five LODO test folds must cover all 526 image IDs exactly once.")
    if len(all_test_bases) != EXPECTED_BASE_SPECIMENS or len(set(all_test_bases)) != EXPECTED_BASE_SPECIMENS:
        raise ValueError("The five LODO test folds must cover all 20 physical specimens exactly once.")
    for coating, levels in validation_levels_by_coating.items():
        if len(levels) != 5 or set(levels) != set(DEFECT_LEVELS):
            raise ValueError(f"Validation schedule is unbalanced for {coating}: {levels}")
    audit = {
        "total_images": len(metadata),
        "corrosion_containing_images": EXPECTED_CORROSION_IMAGES,
        "background_only_images": EXPECTED_BACKGROUND_IMAGES,
        "physical_specimens": EXPECTED_BASE_SPECIMENS,
        "test_images_across_folds": len(all_test_ids),
        "test_images_unique_across_folds": len(set(all_test_ids)),
        "validation_defect_levels_by_coating": validation_levels_by_coating,
        "folds": fold_audit,
    }
    return validated, metadata, metadata_path, audit


def safe_torch_load(path: Path, device: torch.device) -> Any:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def prepare_masks(masks: torch.Tensor, device: torch.device) -> torch.Tensor:
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3:
        raise ValueError(f"Expected masks (B,H,W), received {tuple(masks.shape)}.")
    if masks.is_floating_point():
        masks = masks.round()
    masks = masks.to(device=device, dtype=torch.long, non_blocking=True)
    values = set(int(value) for value in torch.unique(masks).detach().cpu().tolist())
    if not values.issubset({0, 1}):
        raise ValueError(f"Expected binary GT values {{0,1}}, got {sorted(values)}.")
    return masks


def calculate_image_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, Any]:
    if prediction.ndim != 2 or target.ndim != 2 or prediction.shape != target.shape:
        raise ValueError(f"Expected matching 2D masks; got {tuple(prediction.shape)} and {tuple(target.shape)}.")
    pred = prediction == 1
    gt = target == 1
    tp = int((pred & gt).sum().item())
    fp = int((pred & ~gt).sum().item())
    fn = int((~pred & gt).sum().item())
    tn = int((~pred & ~gt).sum().item())
    total_pixels = int(target.numel())
    if total_pixels <= 0:
        raise ValueError("Encountered a mask with zero pixels.")
    pred_count = tp + fp
    gt_count = tp + fn
    gt_coverage = 100.0 * gt_count / total_pixels
    pred_coverage = 100.0 * pred_count / total_pixels
    has_corrosion = gt_count > 0
    eps = 1e-7
    result: dict[str, Any] = {
        "image_type": "corrosion" if has_corrosion else "background_only",
        "gt_coverage_pct": float(gt_coverage),
        "pred_coverage_pct": float(pred_coverage),
        "coverage_error_pp": float(pred_coverage - gt_coverage),
        "absolute_coverage_error_pp": float(abs(pred_coverage - gt_coverage)),
        "ground_truth_corrosion_pixels": gt_count,
        "predicted_corrosion_pixels": pred_count,
        "intersection_pixels": tp,
        "false_positive_pixels": fp,
        "false_negative_pixels": fn,
        "true_negative_pixels": tn,
        "pixel_accuracy": float((tp + tn) / total_pixels),
        "clean_image_false_positive": bool((not has_corrosion) and pred_count > 0),
        "dice": np.nan,
        "iou": np.nan,
        "precision": np.nan,
        "recall": np.nan,
    }
    if has_corrosion:
        result.update({
            "dice": float(2.0 * tp / (2.0 * tp + fp + fn + eps)),
            "iou": float(tp / (tp + fp + fn + eps)),
            "precision": float(tp / (tp + fp + eps)),
            "recall": float(tp / (tp + fn + eps)),
        })
    return result


def load_model_for_checkpoint(
    held_out_level: str,
    validated_fold: dict[str, Any],
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = safe_torch_load(checkpoint_path, torch.device("cpu"))
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must be a dictionary: {checkpoint_path}")
    state_dict = checkpoint.get("model")
    if not isinstance(state_dict, dict) or not state_dict:
        raise KeyError(f"Checkpoint has no non-empty 'model' state_dict: {checkpoint_path}")

    expected_values = {
        "protocol": "LODO",
        "held_out_defect_level": held_out_level,
        "fold_index": int(validated_fold["fold_index"]),
        "fold_number": int(validated_fold["fold_number"]),
        "checkpoint_selection": EXPECTED_CHECKPOINT_SELECTION,
    }
    if checkpoint.get("model_name") != "DeepLabV3+":
        raise ValueError(
            f"Checkpoint model_name must be 'DeepLabV3+', found {checkpoint.get('model_name')!r}."
        )
    for key, expected in expected_values.items():
        if checkpoint.get(key) != expected:
            raise ValueError(
                f"Checkpoint metadata mismatch for {key}: expected {expected!r}, "
                f"found {checkpoint.get(key)!r} in {checkpoint_path}."
            )
    for checkpoint_key, split_key in (("train_base_ids", "train"), ("val_base_ids", "val"), ("test_base_ids", "test")):
        observed = set(checkpoint.get(checkpoint_key, []))
        expected = set(validated_fold["base_ids"][split_key])
        if observed != expected:
            raise ValueError(f"Checkpoint {checkpoint_key} do not match the LODO split JSON.")

    model_cfg = MODEL_CONFIGS["deeplabv3plus"]
    backbone = str(model_cfg.get("backbone", "mobilenet_v2"))
    expected_pretrained = bool(model_cfg.get("pretrained", True))
    checkpoint_backbone = str(checkpoint.get("backbone", ""))
    if checkpoint_backbone != backbone:
        raise ValueError(
            f"Backbone mismatch: configs specify {backbone!r}, checkpoint has {checkpoint_backbone!r}."
        )
    checkpoint_pretrained = checkpoint.get("pretrained")
    if checkpoint_pretrained is None or bool(checkpoint_pretrained) != expected_pretrained:
        raise ValueError(
            f"Pretrained setting mismatch: configs specify {expected_pretrained!r}, "
            f"checkpoint has {checkpoint_pretrained!r}."
        )
    if any(str(key).startswith("module.") for key in state_dict):
        raise ValueError("Checkpoint state_dict has an unexpected DDP 'module.' prefix.")
    model = smp.DeepLabV3Plus(
        encoder_name=backbone,
        encoder_weights=None,
        in_channels=3,
        classes=2,
    )
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

    epoch = int(checkpoint.get("epoch", -1))
    best_val_loss = float(checkpoint.get("best_val_loss", float("nan")))
    if epoch < 1 or not math.isfinite(best_val_loss):
        raise ValueError(f"Invalid checkpoint epoch/best_val_loss: {epoch}/{best_val_loss}.")
    checkpoint_info = {
        "checkpoint_epoch": epoch,
        "checkpoint_best_val_loss": best_val_loss,
        "checkpoint_best_val_dice": float(checkpoint["best_val_dice"]) if checkpoint.get("best_val_dice") is not None else None,
        "checkpoint_selection": str(checkpoint["checkpoint_selection"]),
        "checkpoint_backbone": checkpoint_backbone,
        "checkpoint_pretrained": checkpoint_pretrained,
        "checkpoint_seed": int(checkpoint["seed"]) if checkpoint.get("seed") is not None else None,
        "checkpoint_world_size": int(checkpoint["world_size"]) if checkpoint.get("world_size") is not None else None,
        "checkpoint_per_gpu_batch_size": int(checkpoint["per_gpu_batch_size"]) if checkpoint.get("per_gpu_batch_size") is not None else None,
        "checkpoint_learning_rate": float(checkpoint["learning_rate"]) if checkpoint.get("learning_rate") is not None else None,
        "checkpoint_weight_decay": float(checkpoint["weight_decay"]) if checkpoint.get("weight_decay") is not None else None,
    }
    print(
        f"Checkpoint verified | held-out={held_out_level} | epoch={epoch} "
        f"| best val CE={best_val_loss:.6f} | backbone={backbone}"
    )
    return model, checkpoint_info


def evaluate_one_fold(
    held_out_level: str,
    validated_fold: dict[str, Any],
    checkpoint_dir: Path,
    output_dir: Path,
    device: torch.device,
) -> tuple[dict[str, Any], pd.DataFrame]:
    fold = validated_fold["fold"]
    test_data = fold["test"]
    fold_index = int(validated_fold["fold_index"])
    checkpoint_path = checkpoint_dir / f"deeplabv3plus_lodo_{held_out_level}" / "best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing DeepLabV3+ LODO checkpoint: {checkpoint_path}")

    print(f"\nDevice: {device} | Model: DeepLabV3+ | Held-out defect level: {held_out_level}")
    print(f"Checkpoint: {checkpoint_path}")
    model, checkpoint_info = load_model_for_checkpoint(
        held_out_level, validated_fold, checkpoint_path, device
    )

    test_dataset = CorrosionDataset(
        test_data["images"], test_data["masks"], transform=get_val_transform()
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    records: list[dict[str, Any]] = []
    sample_index = 0
    with torch.inference_mode():
        for images, masks in tqdm(test_loader, desc=f"Eval DeepLabV3+ LODO {held_out_level}"):
            images = images.to(device, non_blocking=True)
            targets = prepare_masks(masks, device)
            logits = model(images)
            if logits.ndim != 4 or logits.shape[1] != 2:
                raise ValueError(f"Expected DeepLabV3+ logits (B,2,H,W), got {tuple(logits.shape)}.")
            if logits.shape[-2:] != targets.shape[-2:]:
                logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
            predictions = torch.argmax(logits, dim=1)
            for prediction, target in zip(predictions, targets):
                if sample_index >= len(test_data["specimens"]):
                    raise RuntimeError(f"LODO {held_out_level}: DataLoader returned extra test samples.")
                specimen_id = str(test_data["specimens"][sample_index]).strip()
                base_id = get_base_id(specimen_id)
                coating, specimen_level = split_base_id(base_id)
                metrics = calculate_image_metrics(prediction, target)
                records.append({
                    "protocol": "LODO",
                    "fold": fold_index + 1,
                    "fold_index": fold_index,
                    "held_out_defect_level": held_out_level,
                    "base_id": base_id,
                    "coating": coating,
                    "specimen_defect_level": specimen_level,
                    "specimen_id": specimen_id,
                    "image_path": test_data["images"][sample_index],
                    "mask_path": test_data["masks"][sample_index],
                    **metrics,
                })
                sample_index += 1
    if sample_index != len(test_data["specimens"]):
        raise RuntimeError(
            f"LODO {held_out_level}: evaluated {sample_index} images, "
            f"expected {len(test_data['specimens'])}."
        )

    per_image = pd.DataFrame(records)
    corrosion = per_image[per_image["image_type"] == "corrosion"]
    background = per_image[per_image["image_type"] == "background_only"]
    observed_counts = {"total": len(per_image), "corrosion": len(corrosion), "background_only": len(background)}
    expected_total = int(validated_fold["image_counts"]["test"])
    expected_background = EXPECTED_BACKGROUND_COUNTS["test"]
    expected_counts = {
        "total": expected_total,
        "corrosion": expected_total - expected_background,
        "background_only": expected_background,
    }
    if observed_counts != expected_counts:
        raise RuntimeError(f"LODO {held_out_level}: expected {expected_counts}, observed {observed_counts}.")
    if corrosion.empty:
        raise RuntimeError(f"LODO {held_out_level}: test fold has no corrosion-containing images.")

    summary: dict[str, Any] = {
        "protocol": "LODO",
        "fold": fold_index + 1,
        "fold_index": fold_index,
        "held_out_defect_level": held_out_level,
        "n_total": int(len(per_image)),
        "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
        "dice_corroded_image_mean": float(corrosion["dice"].mean()),
        "iou_corroded_image_mean": float(corrosion["iou"].mean()),
        "precision_corroded_image_mean": float(corrosion["precision"].mean()),
        "recall_corroded_image_mean": float(corrosion["recall"].mean()),
        "coverage_mae_all_image_mean_pp": float(per_image["absolute_coverage_error_pp"].mean()),
        "coverage_bias_all_image_mean_pp": float(per_image["coverage_error_pp"].mean()),
        **checkpoint_info,
    }

    fold_output_dir = output_dir / f"deeplabv3plus_lodo_{held_out_level}"
    fold_output_dir.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(fold_output_dir / "eval_per_image.csv", index=False)
    with (fold_output_dir / "eval_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"\n--- DeepLabV3+ LODO | held-out defect level {held_out_level} ---")
    print(f"Test images: {summary['n_total']} total | {summary['n_corroded']} corrosion | {summary['n_background']} background-only")
    for metric in ("dice", "iou", "precision", "recall"):
        print(f"{metric.capitalize():<10}: {summary[f'{metric}_corroded_image_mean'] * 100.0:.2f}% (corrosion images)")
    print(f"Coverage MAE : {summary['coverage_mae_all_image_mean_pp']:.4f} pp (all images)")
    print(f"Coverage bias: {summary['coverage_bias_all_image_mean_pp']:+.4f} pp (all images)")
    return summary, per_image


def mean_sample_sd(values: list[float]) -> tuple[float | None, float | None]:
    finite = np.asarray([float(value) for value in values if value is not None and np.isfinite(float(value))], dtype=float)
    if finite.size == 0:
        return None, None
    return float(finite.mean()), float(finite.std(ddof=1)) if finite.size > 1 else 0.0


def build_overall_summary(
    fold_summaries: list[dict[str, Any]],
    all_per_image: pd.DataFrame,
    selected_levels: list[str],
) -> dict[str, Any]:
    corrosion = all_per_image.loc[all_per_image["image_type"] == "corrosion"]
    background = all_per_image.loc[all_per_image["image_type"] == "background_only"]
    missing_levels = [level for level in DEFECT_LEVELS if level not in selected_levels]
    complete = len(selected_levels) == len(DEFECT_LEVELS) and not missing_levels
    overall: dict[str, Any] = {
        "protocol": "Leave-One-Defect-Level-Out (LODO)",
        "model": "DeepLabV3+",
        "n_folds_expected": len(DEFECT_LEVELS),
        "n_folds_evaluated": len(fold_summaries),
        "complete_5fold_lodo": bool(complete),
        "evaluated_defect_levels": list(selected_levels),
        "missing_defect_levels": missing_levels,
        "n_total": int(len(all_per_image)),
        "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
        "fold_image_counts": {
            str(row["held_out_defect_level"]): {
                "total": int(row["n_total"]),
                "corrosion": int(row["n_corroded"]),
                "background_only": int(row["n_background"]),
            }
            for row in fold_summaries
        },
    }
    for metric in ("dice", "iou", "precision", "recall"):
        macro_mean, macro_sd = mean_sample_sd([
            row[f"{metric}_corroded_image_mean"] for row in fold_summaries
        ])
        overall[f"{metric}_macro_mean_across_defect_levels_pct"] = macro_mean * 100.0 if macro_mean is not None else None
        overall[f"{metric}_macro_sd_between_defect_levels_pp"] = macro_sd * 100.0 if macro_sd is not None else None
        overall[f"{metric}_imagewise_mean_corroded_pct"] = float(corrosion[metric].mean() * 100.0) if not corrosion.empty else None

    for metric, source_key, column in (
        ("coverage_mae", "coverage_mae_all_image_mean_pp", "absolute_coverage_error_pp"),
        ("coverage_bias", "coverage_bias_all_image_mean_pp", "coverage_error_pp"),
    ):
        macro_mean, macro_sd = mean_sample_sd([row[source_key] for row in fold_summaries])
        overall[f"{metric}_macro_mean_across_defect_levels_pp"] = macro_mean
        overall[f"{metric}_macro_sd_between_defect_levels_pp"] = macro_sd
        overall[f"{metric}_imagewise_mean_all_images_pp"] = float(all_per_image[column].mean()) if not all_per_image.empty else None

    if complete:
        observed = {"total": overall["n_total"], "corrosion": overall["n_corroded"], "background_only": overall["n_background"]}
        expected = {"total": EXPECTED_TOTAL_IMAGES, "corrosion": EXPECTED_CORROSION_IMAGES, "background_only": EXPECTED_BACKGROUND_IMAGES}
        if observed != expected:
            raise RuntimeError(f"Completed LODO evaluation expected {expected}, observed {observed}.")
    return overall


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DeepLabV3+ checkpoints on the five LODO test folds.")
    parser.add_argument("--defect-levels", nargs="+", choices=DEFECT_LEVELS, default=list(DEFECT_LEVELS))
    parser.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_levels = list(dict.fromkeys(args.defect_levels))
    if len(selected_levels) != len(args.defect_levels):
        raise ValueError("Duplicate defect levels were supplied.")
    selected_levels = [level for level in DEFECT_LEVELS if level in selected_levels]

    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"DEVICE is configured as {device}, but CUDA is unavailable.")
    checkpoint_dir = resolve_path(args.checkpoint_dir)
    output_dir = resolve_path(args.output_dir)

    # Validate all five folds and all source files even when only a subset of
    # held-out defect levels is selected for evaluation.
    validated, metadata, metadata_path, split_audit = validate_all_lodo_splits()
    checkpoint_paths = {
        level: checkpoint_dir / f"deeplabv3plus_lodo_{level}" / "best.pth"
        for level in selected_levels
    }
    missing = [path for path in checkpoint_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing DeepLabV3+ LODO checkpoint(s):\n" + "\n".join(map(str, missing)))

    manifest_path = checkpoint_dir / "deeplabv3plus_lodo_checked_final_run_config.json"
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("protocol") != "LODO" or manifest.get("model") != "DeepLabV3+":
            raise ValueError(f"Unexpected training run manifest: {manifest_path}")
        manifest_levels = manifest.get("selected_defect_levels_for_this_run")
        if manifest_levels is not None:
            not_listed = set(selected_levels) - set(map(str, manifest_levels))
            # A manifest may describe a later partial run; checkpoints are
            # still verified individually against their own fold metadata.
            if not_listed:
                print(f"Note: requested levels {sorted(not_listed)} are not in the latest run manifest; verifying their checkpoints individually.")

    print("\nDeepLabV3+ LODO evaluation preflight passed.")
    print(f"Project root: {BASE_DIR}")
    print(f"Metadata: {metadata_path}")
    print(f"Split JSON: {COMBINED_SPLIT_PATH}")
    print(f"Metadata rows: {len(metadata)} | selected levels: {selected_levels}")
    print(f"Checkpoint directory: {checkpoint_dir}")
    print(f"Evaluation output directory: {output_dir}")
    print(f"Device: {device}")

    output_dir.mkdir(parents=True, exist_ok=True)
    fold_summaries: list[dict[str, Any]] = []
    per_image_frames: list[pd.DataFrame] = []
    for level in selected_levels:
        summary, per_image = evaluate_one_fold(
            level, validated[level], checkpoint_dir, output_dir, device
        )
        fold_summaries.append(summary)
        per_image_frames.append(per_image)
    if not per_image_frames:
        raise RuntimeError("No LODO folds were evaluated.")

    all_per_image = pd.concat(per_image_frames, ignore_index=True)
    duplicates = all_per_image.loc[all_per_image["specimen_id"].duplicated(keep=False), "specimen_id"].tolist()
    if duplicates:
        raise RuntimeError(f"Duplicate image-level IDs across evaluated LODO test folds: {duplicates[:10]}")

    overall = build_overall_summary(fold_summaries, all_per_image, selected_levels)
    summary_df = pd.DataFrame(fold_summaries)
    all_per_image_path = output_dir / "deeplabv3plus_lodo_all_per_image.csv"
    fold_summary_path = output_dir / "deeplabv3plus_lodo_summary.csv"
    overall_path = output_dir / "deeplabv3plus_lodo_overall_summary.json"
    complete_path = output_dir / "deeplabv3plus_lodo_evaluation_summary.json"
    all_per_image.to_csv(all_per_image_path, index=False)
    summary_df.to_csv(fold_summary_path, index=False)
    complete_payload = {
        "protocol": "Leave-One-Defect-Level-Out (LODO)",
        "model": "DeepLabV3+",
        "checkpoint_dir": str(checkpoint_dir),
        "evaluation_output_dir": str(output_dir),
        "metadata_csv": str(metadata_path),
        "split_json": str(COMBINED_SPLIT_PATH.resolve()),
        "split_audit": split_audit,
        "evaluated_defect_levels": selected_levels,
        "overall": overall,
        "fold_results": fold_summaries,
    }
    for path, payload in ((overall_path, overall), (complete_path, complete_payload)):
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        temporary.replace(path)

    print("\n" + "=" * 78)
    print("DeepLabV3+ LODO SUMMARY")
    print("=" * 78)
    print(
        f"Folds evaluated: {overall['n_folds_evaluated']}/{overall['n_folds_expected']} | "
        f"Complete: {overall['complete_5fold_lodo']}"
    )
    print(
        f"Images: {overall['n_total']} total | {overall['n_corroded']} corrosion | "
        f"{overall['n_background']} background-only"
    )
    print("\nMacro mean +/- sample SD between held-out defect levels (%):")
    for metric in ("dice", "iou", "precision", "recall"):
        mean_value = overall[f"{metric}_macro_mean_across_defect_levels_pct"]
        sd_value = overall[f"{metric}_macro_sd_between_defect_levels_pp"]
        if mean_value is not None:
            print(f"  {metric.capitalize():<10}: {mean_value:.2f} +/- {sd_value:.2f}%")
    print("\nImage-wise mean (%), corrosion-containing images:")
    for metric in ("dice", "iou", "precision", "recall"):
        value = overall[f"{metric}_imagewise_mean_corroded_pct"]
        if value is not None:
            print(f"  {metric.capitalize():<10}: {value:.2f}%")
    print("\nCoverage metrics (all test images, including background-only):")
    for metric in ("coverage_mae", "coverage_bias"):
        macro_mean = overall[f"{metric}_macro_mean_across_defect_levels_pp"]
        macro_sd = overall[f"{metric}_macro_sd_between_defect_levels_pp"]
        imagewise = overall[f"{metric}_imagewise_mean_all_images_pp"]
        sign = "+" if metric == "coverage_bias" else ""
        if macro_mean is not None:
            print(f"  {metric}: macro {macro_mean:{sign}.4f} +/- {macro_sd:.4f} pp | image-wise {imagewise:{sign}.4f} pp")
    print("\nSaved outputs:")
    print(f"  Per-image CSV: {all_per_image_path}")
    print(f"  Per-fold summary CSV: {fold_summary_path}")
    print(f"  Overall summary JSON: {overall_path}")
    print(f"  Complete evaluation JSON: {complete_path}")


if __name__ == "__main__":
    main()
