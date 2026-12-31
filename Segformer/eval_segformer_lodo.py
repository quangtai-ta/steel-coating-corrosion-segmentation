"""Evaluate SegFormer checkpoints for the five Leave-One-Defect-Level-Out (LODO) folds.

Evaluation protocol
-------------------
- Reads the exact five-fold split definitions from dataset/lodo_splits/lodo_splits.json.
- Evaluates only each fold's held-out test partition; train/validation are never
  loaded into the model evaluation DataLoader.
- Loads checkpoints created by train_segformer_lodo_ddp_checked_final.py:
      <checkpoint-dir>/segformer_lodo_<defect_level>/best.pth
- Verifies checkpoint protocol, held-out defect level, fold index, model name,
  training objective, checkpoint-selection rule and specimen assignments.
- Computes Dice, IoU, precision and recall only for images whose actual GT mask
  contains corrosion. Background-only status is determined from the GT mask,
  not inferred from the image ID or metadata.
- Computes GT/predicted coverage, coverage MAE and signed coverage bias directly
  from the evaluation-resolution binary masks for ALL test images, including
  background-only images. metadata['rust_percentage'] is not used.
- Exports per-image results, per-fold summaries, an overall summary and a
  combined per-image CSV.

Default checkpoint layout:
    <SAVE_DIR>/segformer_lodo_checked_final/
        segformer_lodo_0.03/best.pth
        segformer_lodo_0.1/best.pth
        segformer_lodo_0.3/best.pth
        segformer_lodo_1/best.pth
        segformer_lodo_3/best.pth

Run:
    python eval_segformer_lodo_checked_final.py
    python eval_segformer_lodo_checked_final.py --defect-levels 0.03 0.1
    python eval_segformer_lodo_checked_final.py --checkpoint-dir "..." --output-dir "..."
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import SegformerConfig, SegformerForSemanticSegmentation


def find_project_root() -> Path:
    """Locate the project root containing shared_utils and configs."""
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        has_configs = (
            (candidate / "configs.py").is_file()
            or (candidate / "configs").is_dir()
            or (candidate / "configs").is_file()
        )
        if (candidate / "shared_utils").is_dir() and has_configs:
            return candidate
    raise FileNotFoundError(
        "Could not locate the project root containing shared_utils/ and configs. "
        "Place this evaluator in the project root or one of its subdirectories."
    )


BASE_DIR = find_project_root()
sys.path.insert(0, str(BASE_DIR))

from configs import DEVICE, METADATA_PATH, MODEL_CONFIGS, SAVE_DIR  # noqa: E402
from shared_utils.augmentation import get_val_transform  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402


# ---------------------------------------------------------------------------
# Protocol constants and paths
# ---------------------------------------------------------------------------
COATINGS = ("1F", "2U", "3S", "4C")
DEFECT_LEVELS = ("0.03", "0.1", "0.3", "1", "3")
EXPECTED_TOTAL_IMAGES = 526
EXPECTED_CORROSION_IMAGES = 506
EXPECTED_BACKGROUND_IMAGES = 20
EXPECTED_PHYSICAL_SPECIMENS = 20
EXPECTED_BASE_COUNTS = {"train": 12, "val": 4, "test": 4}
EXPECTED_BACKGROUND_COUNTS = {"train": 12, "val": 4, "test": 4}
EXPECTED_TRAINING_OBJECTIVE = "pixelwise_cross_entropy"
EXPECTED_CHECKPOINT_SELECTION = "lowest_sample_weighted_validation_loss_all_images"
EXPECTED_PROTOCOL = "LODO"
BACKGROUND_SUFFIX_TO_LEVEL = {
    "A": "0.03",
    "B": "0.1",
    "C": "0.3",
    "D": "1",
    "E": "3",
}
BACKGROUND_PATTERN = __import__("re").compile(r"^(1F|2U|3S|4C)-0-0-([A-E])$")

DATASET_DIR = BASE_DIR / "dataset"
SPLIT_DIR = DATASET_DIR / "lodo_splits"
COMBINED_SPLIT_PATH = SPLIT_DIR / "lodo_splits.json"
METADATA_FILE = Path(str(METADATA_PATH)).expanduser()
if not METADATA_FILE.is_absolute():
    candidates = (Path.cwd() / METADATA_FILE, BASE_DIR / METADATA_FILE)
    METADATA_FILE = next((p for p in candidates if p.is_file()), candidates[-1])
METADATA_FILE = METADATA_FILE.resolve()

SAVE_ROOT = Path(str(SAVE_DIR)).expanduser()
if not SAVE_ROOT.is_absolute():
    SAVE_ROOT = BASE_DIR / SAVE_ROOT
SAVE_ROOT = SAVE_ROOT.resolve()
DEFAULT_CHECKPOINT_DIR = SAVE_ROOT / "segformer_lodo_checked_final"
RUN_CONFIG_FILENAME = "segformer_lodo_checked_final_run_config.json"
DEFAULT_OUTPUT_DIR = DEFAULT_CHECKPOINT_DIR / "segformer_lodo_evaluation"


# ---------------------------------------------------------------------------
# Path and ID helpers
# ---------------------------------------------------------------------------
def resolve_project_path(value: Any, label: str) -> Path:
    path = Path(str(value)).expanduser()
    candidates = (path,) if path.is_absolute() else (Path.cwd() / path, BASE_DIR / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find {label} {str(value)!r}. Checked: "
        + "; ".join(str(p) for p in candidates)
    )


def resolve_output_path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


def basename(value: Any) -> str:
    return str(value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def normalize_specimen_id(value: Any) -> str:
    name = str(value).strip().replace("\\", "/").split("/")[-1]
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return name


def get_base_id(image_specimen_id: Any) -> str:
    """Map an image-level ID to its physical specimen, including clean controls."""
    name = normalize_specimen_id(image_specimen_id)
    background_match = BACKGROUND_PATTERN.fullmatch(name)
    if background_match:
        coating, suffix = background_match.groups()
        return f"{coating}-{BACKGROUND_SUFFIX_TO_LEVEL[suffix]}"

    parts = name.split("-")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse image-level specimen_id: {image_specimen_id!r}")
    coating, defect_level = parts[0], parts[1]
    if coating not in COATINGS:
        raise ValueError(f"Unknown coating {coating!r} in {image_specimen_id!r}.")
    if defect_level not in DEFECT_LEVELS:
        raise ValueError(f"Unknown defect level {defect_level!r} in {image_specimen_id!r}.")
    return f"{coating}-{defect_level}"


def is_background_id(image_specimen_id: Any) -> bool:
    return BACKGROUND_PATTERN.fullmatch(normalize_specimen_id(image_specimen_id)) is not None


def split_base_id(base_id: str) -> Tuple[str, str]:
    parts = str(base_id).split("-", maxsplit=1)
    if len(parts) != 2:
        raise ValueError(f"Invalid physical base specimen ID: {base_id!r}")
    return parts[0], parts[1]


def resolve_dataset_file(value: Any, label: str, cache: Dict[str, str]) -> str:
    raw = str(value).strip()
    if not raw:
        raise ValueError(f"Empty path for {label}.")
    if raw in cache:
        return cache[raw]
    path = Path(raw).expanduser()
    if path.is_absolute():
        candidates = (path,)
    else:
        candidates = (DATASET_DIR / path, BASE_DIR / path, Path.cwd() / path)
    for candidate in candidates:
        if candidate.is_file():
            resolved = str(candidate.resolve())
            cache[raw] = resolved
            return resolved
    raise FileNotFoundError(
        f"Missing {label}: {raw!r}. Checked: " + "; ".join(str(p) for p in candidates)
    )


# ---------------------------------------------------------------------------
# Metadata and LODO split validation
# ---------------------------------------------------------------------------
def load_metadata() -> pd.DataFrame:
    if not METADATA_FILE.is_file():
        raise FileNotFoundError(f"metadata.csv not found: {METADATA_FILE}")
    metadata = pd.read_csv(METADATA_FILE)
    required = {"specimen_id", "image_path", "mask_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing required columns: {sorted(missing)}")
    if len(metadata) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_IMAGES} metadata rows, found {len(metadata)}."
        )
    if metadata[list(required)].isna().any().any():
        raise ValueError("metadata.csv contains missing specimen_id/image_path/mask_path values.")

    metadata = metadata.copy()
    for column in required:
        metadata[column] = metadata[column].astype(str).str.strip()
    if metadata["specimen_id"].duplicated().any():
        duplicates = metadata.loc[
            metadata["specimen_id"].duplicated(keep=False), "specimen_id"
        ].tolist()
        raise ValueError(f"Duplicate specimen_id values in metadata: {duplicates[:10]}")
    for column in ("image_path", "mask_path"):
        duplicate_names = metadata[column].map(basename).duplicated(keep=False)
        if duplicate_names.any():
            examples = metadata.loc[duplicate_names, column].tolist()[:10]
            raise ValueError(f"Duplicate {column} basenames in metadata: {examples}")

    metadata["base_id"] = metadata["specimen_id"].apply(get_base_id)
    metadata["is_background_id"] = metadata["specimen_id"].apply(is_background_id)
    expected_bases = {f"{coating}-{level}" for coating in COATINGS for level in DEFECT_LEVELS}
    actual_bases = set(metadata["base_id"].unique())
    if actual_bases != expected_bases:
        raise ValueError(
            "Metadata must describe the expected 4 coatings x 5 defect levels. "
            f"Missing={sorted(expected_bases - actual_bases)}, "
            f"unexpected={sorted(actual_bases - expected_bases)}."
        )

    n_background_ids = int(metadata["is_background_id"].sum())
    n_corrosion_ids = len(metadata) - n_background_ids
    if n_background_ids != EXPECTED_BACKGROUND_IMAGES or n_corrosion_ids != EXPECTED_CORROSION_IMAGES:
        raise ValueError(
            "Unexpected image-ID counts in metadata: "
            f"corrosion-style IDs={n_corrosion_ids}, background-style IDs={n_background_ids}."
        )
    bg_per_base = metadata.loc[metadata["is_background_id"]].groupby("base_id").size().to_dict()
    if set(bg_per_base) != expected_bases or any(value != 1 for value in bg_per_base.values()):
        raise ValueError(
            "Expected exactly one mapped background-only image ID per physical specimen; "
            f"observed={bg_per_base}."
        )

    if "paint_type" in metadata.columns:
        paint = metadata["paint_type"].astype(str).str.strip()
        derived = metadata["base_id"].map(lambda value: split_base_id(value)[0])
        mismatch = paint != derived
        if mismatch.any():
            raise ValueError(
                "metadata.paint_type disagrees with the coating encoded in specimen_id:\n"
                + metadata.loc[mismatch, ["specimen_id", "paint_type", "base_id"]]
                .head(10).to_string(index=False)
            )

    print("Metadata validated:")
    print(f"  Images: {len(metadata)} | corrosion-style IDs: {n_corrosion_ids} | background IDs: {n_background_ids}")
    print(f"  Physical specimens: {metadata['base_id'].nunique()}")
    return metadata


def validate_one_fold(
    fold: Dict[str, Any],
    fold_index: int,
    held_out_level: str,
    metadata: pd.DataFrame,
    metadata_index: pd.DataFrame,
    path_cache: Dict[str, str],
) -> Dict[str, Any]:
    fold_label = f"LODO fold {fold_index + 1} (held-out defect level {held_out_level})"
    if not isinstance(fold, dict) or int(fold.get("fold", -1)) != fold_index:
        raise ValueError(
            f"{fold_label}: expected fold={fold_index}, got "
            f"{fold.get('fold') if isinstance(fold, dict) else type(fold).__name__}."
        )

    base_sets: Dict[str, set[str]] = {}
    image_sets: Dict[str, set[str]] = {}
    normalized_fold = dict(fold)
    image_counts: Dict[str, int] = {}
    background_counts: Dict[str, int] = {}
    for part in ("train", "val", "test"):
        section = fold.get(part)
        if not isinstance(section, dict):
            raise ValueError(f"{fold_label}: missing {part!r} section.")
        for key in ("base_ids", "specimens", "images", "masks"):
            if not isinstance(section.get(key), list):
                raise ValueError(f"{fold_label}/{part}: missing or invalid {key!r} list.")

        bases_declared = [str(value).strip() for value in section["base_ids"]]
        specimen_ids = [str(value).strip() for value in section["specimens"]]
        image_values = [str(value).strip() for value in section["images"]]
        mask_values = [str(value).strip() for value in section["masks"]]
        if len(bases_declared) != len(set(bases_declared)):
            raise ValueError(f"{fold_label}/{part}: duplicate base_ids.")
        if not specimen_ids or not (len(specimen_ids) == len(image_values) == len(mask_values)):
            raise ValueError(f"{fold_label}/{part}: image/mask/specimen lists are empty or misaligned.")
        for label, values in (("specimens", specimen_ids), ("images", image_values), ("masks", mask_values)):
            if len(values) != len(set(values)):
                raise ValueError(f"{fold_label}/{part}: duplicate entries in {label}.")
        if len({basename(value) for value in image_values}) != len(image_values):
            raise ValueError(f"{fold_label}/{part}: duplicate image basenames.")
        if len({basename(value) for value in mask_values}) != len(mask_values):
            raise ValueError(f"{fold_label}/{part}: duplicate mask basenames.")

        derived_base_by_id = {specimen_id: get_base_id(specimen_id) for specimen_id in specimen_ids}
        derived_bases = set(derived_base_by_id.values())
        if derived_bases != set(bases_declared):
            raise ValueError(
                f"{fold_label}/{part}: base_ids disagree with specimen IDs. "
                f"Declared={sorted(bases_declared)}, derived={sorted(derived_bases)}."
            )
        if len(derived_bases) != EXPECTED_BASE_COUNTS[part]:
            raise ValueError(
                f"{fold_label}/{part}: expected {EXPECTED_BASE_COUNTS[part]} physical specimens, "
                f"found {len(derived_bases)}."
            )

        missing_ids = [value for value in specimen_ids if value not in metadata_index.index]
        if missing_ids:
            raise ValueError(f"{fold_label}/{part}: IDs absent from metadata: {missing_ids[:10]}")
        rows = metadata_index.loc[specimen_ids].reset_index(drop=True)

        resolved_images: List[str] = []
        resolved_masks: List[str] = []
        for specimen_id, split_image, split_mask, (_, row) in zip(
            specimen_ids, image_values, mask_values, rows.iterrows()
        ):
            if basename(split_image) != basename(row["image_path"]):
                raise ValueError(f"{fold_label}/{part}: image path mismatch for {specimen_id}.")
            if basename(split_mask) != basename(row["mask_path"]):
                raise ValueError(f"{fold_label}/{part}: mask path mismatch for {specimen_id}.")
            resolved_split_image = resolve_dataset_file(split_image, f"{fold_label}/{part} image", path_cache)
            resolved_meta_image = resolve_dataset_file(row["image_path"], "metadata image", path_cache)
            resolved_split_mask = resolve_dataset_file(split_mask, f"{fold_label}/{part} mask", path_cache)
            resolved_meta_mask = resolve_dataset_file(row["mask_path"], "metadata mask", path_cache)
            if not Path(resolved_split_image).samefile(Path(resolved_meta_image)):
                raise ValueError(f"{fold_label}/{part}: split and metadata image paths resolve differently for {specimen_id}.")
            if not Path(resolved_split_mask).samefile(Path(resolved_meta_mask)):
                raise ValueError(f"{fold_label}/{part}: split and metadata mask paths resolve differently for {specimen_id}.")
            resolved_images.append(resolved_split_image)
            resolved_masks.append(resolved_split_mask)

        clean_count = sum(is_background_id(value) for value in specimen_ids)
        if clean_count != EXPECTED_BACKGROUND_COUNTS[part]:
            raise ValueError(
                f"{fold_label}/{part}: expected {EXPECTED_BACKGROUND_COUNTS[part]} mapped background images, "
                f"found {clean_count}."
            )
        image_counts[part] = len(specimen_ids)
        background_counts[part] = int(clean_count)
        image_sets[part] = set(specimen_ids)
        base_sets[part] = derived_bases
        normalized_section = dict(section)
        normalized_section["specimens"] = specimen_ids
        normalized_section["images"] = resolved_images
        normalized_section["masks"] = resolved_masks
        normalized_section["base_ids"] = sorted(derived_bases)
        normalized_fold[part] = normalized_section

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if image_sets[left] & image_sets[right] or base_sets[left] & base_sets[right]:
            raise ValueError(f"{fold_label}: image/specimen leakage between {left} and {right}.")

    if set.union(*base_sets.values()) != set(metadata["base_id"].unique()):
        raise ValueError(f"{fold_label}: train/val/test do not cover all 20 physical specimens.")
    if set.union(*image_sets.values()) != set(metadata["specimen_id"].tolist()):
        raise ValueError(f"{fold_label}: train/val/test do not cover all 526 metadata images.")

    expected_test_bases = {f"{coating}-{held_out_level}" for coating in COATINGS}
    if base_sets["test"] != expected_test_bases:
        raise ValueError(
            f"{fold_label}: test specimens must be {sorted(expected_test_bases)}, "
            f"found {sorted(base_sets['test'])}."
        )

    train_coatings = {coating: 0 for coating in COATINGS}
    val_coatings = {coating: 0 for coating in COATINGS}
    test_coatings = {coating: 0 for coating in COATINGS}
    for base in base_sets["train"]:
        train_coatings[split_base_id(base)[0]] += 1
    for base in base_sets["val"]:
        val_coatings[split_base_id(base)[0]] += 1
    for base in base_sets["test"]:
        test_coatings[split_base_id(base)[0]] += 1
    if train_coatings != {coating: 3 for coating in COATINGS}:
        raise ValueError(f"{fold_label}: expected 3 train specimens per coating, got {train_coatings}.")
    if val_coatings != {coating: 1 for coating in COATINGS}:
        raise ValueError(f"{fold_label}: expected 1 validation specimen per coating, got {val_coatings}.")
    if test_coatings != {coating: 1 for coating in COATINGS}:
        raise ValueError(f"{fold_label}: expected 1 test specimen per coating, got {test_coatings}.")

    validation_levels = {split_base_id(base)[1] for base in base_sets["val"]}
    expected_validation_levels = set(DEFECT_LEVELS) - {held_out_level}
    if validation_levels != expected_validation_levels:
        raise ValueError(
            f"{fold_label}: validation must cover each non-held-out defect level once. "
            f"Expected={sorted(expected_validation_levels)}, found={sorted(validation_levels)}."
        )
    if any(split_base_id(base)[1] == held_out_level for base in base_sets["train"] | base_sets["val"]):
        raise ValueError(f"{fold_label}: held-out defect level leaked into train/validation.")

    # Every physical specimen must have its own mapped background-only image.
    for part in ("train", "val", "test"):
        mapped_bg_bases = {
            get_base_id(value)
            for value in normalized_fold[part]["specimens"]
            if is_background_id(value)
        }
        if mapped_bg_bases != base_sets[part]:
            raise ValueError(f"{fold_label}/{part}: background-only IDs do not map one-to-one to specimens.")

    return {
        "held_out_defect_level": held_out_level,
        "fold_index": fold_index,
        "fold": normalized_fold,
        "image_counts": image_counts,
        "background_counts": background_counts,
        "base_ids": {part: sorted(base_sets[part]) for part in ("train", "val", "test")},
        "test_image_ids": list(normalized_fold["test"]["specimens"]),
        "test_base_ids": sorted(base_sets["test"]),
    }


def load_and_validate_all_splits() -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame, Dict[str, Any]]:
    metadata = load_metadata()
    if not COMBINED_SPLIT_PATH.is_file():
        raise FileNotFoundError(
            f"Combined LODO split JSON not found: {COMBINED_SPLIT_PATH}. "
            "Run create_lodo_splits.py before evaluation."
        )
    with COMBINED_SPLIT_PATH.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list) or len(payload) != len(DEFECT_LEVELS):
        raise ValueError(
            f"Expected exactly {len(DEFECT_LEVELS)} fold objects in {COMBINED_SPLIT_PATH}; "
            f"found {len(payload) if isinstance(payload, list) else type(payload).__name__}."
        )

    metadata_index = metadata.set_index("specimen_id", drop=False)
    path_cache: Dict[str, str] = {}
    validated: Dict[str, Dict[str, Any]] = {}
    all_test_ids: List[str] = []
    all_test_bases: List[str] = []
    validation_levels_by_coating: Dict[str, List[str]] = {coating: [] for coating in COATINGS}
    for index, held_level in enumerate(DEFECT_LEVELS):
        result = validate_one_fold(
            payload[index], index, held_level, metadata, metadata_index, path_cache
        )
        validated[held_level] = result
        all_test_ids.extend(result["test_image_ids"])
        all_test_bases.extend(result["test_base_ids"])
        for base in result["base_ids"]["val"]:
            coating, level = split_base_id(base)
            validation_levels_by_coating[coating].append(level)

    metadata_ids = set(metadata["specimen_id"].tolist())
    metadata_bases = set(metadata["base_id"].unique())
    if len(all_test_ids) != EXPECTED_TOTAL_IMAGES or set(all_test_ids) != metadata_ids:
        raise ValueError(
            "The five LODO test sets must cover all 526 image IDs exactly once. "
            f"Rows={len(all_test_ids)}, unique={len(set(all_test_ids))}, "
            f"missing={len(metadata_ids - set(all_test_ids))}."
        )
    if len(all_test_bases) != EXPECTED_PHYSICAL_SPECIMENS or set(all_test_bases) != metadata_bases:
        raise ValueError("The five LODO test sets must cover all 20 physical specimens exactly once.")
    for coating, levels in validation_levels_by_coating.items():
        if len(levels) != len(DEFECT_LEVELS) or set(levels) != set(DEFECT_LEVELS):
            raise ValueError(
                f"Validation schedule is not balanced for {coating}: observed {levels}."
            )

    split_audit = {
        "total_images": EXPECTED_TOTAL_IMAGES,
        "corrosion_images_by_metadata_id_convention": EXPECTED_CORROSION_IMAGES,
        "background_images_by_metadata_id_convention": EXPECTED_BACKGROUND_IMAGES,
        "physical_specimens": EXPECTED_PHYSICAL_SPECIMENS,
        "test_images_across_folds": len(all_test_ids),
        "test_specimens_across_folds": len(all_test_bases),
        "validation_defect_levels_by_coating": validation_levels_by_coating,
        "fold_image_counts": {
            level: validated[level]["image_counts"] for level in DEFECT_LEVELS
        },
    }
    print("LODO split validation passed: five test folds partition all 526 image IDs and 20 specimens.")
    return validated, metadata, split_audit


def validate_run_config(checkpoint_dir: Path) -> None:
    """Check the run manifest written by train_segformer_lodo_ddp_checked_final.py."""
    run_config_path = checkpoint_dir / RUN_CONFIG_FILENAME
    if not run_config_path.is_file():
        print(
            f"Warning: {RUN_CONFIG_FILENAME} not found beside checkpoints. "
            "Checkpoint-level metadata will still be checked strictly."
        )
        return
    with run_config_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    expected_protocol = "Leave-One-Defect-Level-Out (LODO)"
    if manifest.get("protocol") != expected_protocol:
        raise ValueError(
            f"Run manifest protocol mismatch: expected {expected_protocol!r}, "
            f"found {manifest.get('protocol')!r}."
        )
    training_config = manifest.get("training_config", {})
    configured_model = str(MODEL_CONFIGS.get("segformer", {}).get("model_name", "nvidia/mit-b0"))
    recorded_model = training_config.get("model_name")
    if recorded_model and str(recorded_model) != configured_model:
        raise ValueError(
            f"Run manifest model mismatch: configs={configured_model!r}, manifest={recorded_model!r}."
        )
    selection = training_config.get("checkpoint_selection")
    if selection and selection != EXPECTED_CHECKPOINT_SELECTION:
        raise ValueError(f"Run manifest checkpoint selection mismatch: {selection!r}.")

    manifest_metadata = manifest.get("metadata_path")
    if manifest_metadata and Path(manifest_metadata).resolve() != METADATA_FILE.resolve():
        raise ValueError(
            "Run manifest references a different metadata file: "
            f"{manifest_metadata!r} vs {str(METADATA_FILE)!r}."
        )
    manifest_split = manifest.get("combined_split_path")
    if manifest_split and Path(manifest_split).resolve() != COMBINED_SPLIT_PATH.resolve():
        raise ValueError(
            "Run manifest references a different combined LODO split JSON: "
            f"{manifest_split!r} vs {str(COMBINED_SPLIT_PATH)!r}."
        )
    print(f"LODO run manifest verified: {run_config_path}")


def prepare_masks(masks: torch.Tensor, device: torch.device) -> torch.Tensor:
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3:
        raise ValueError(f"Expected masks with shape (B,H,W) or (B,1,H,W), got {tuple(masks.shape)}.")
    masks = masks.to(device=device, dtype=torch.long, non_blocking=True)
    values = torch.unique(masks)
    if not torch.all((values == 0) | (values == 1)):
        raise ValueError(f"GT masks must be binary 0/1; observed values {values.tolist()}.")
    return masks


def calculate_image_metrics(prediction: torch.Tensor, target: torch.Tensor) -> Dict[str, Any]:
    """Calculate per-image foreground metrics and mask-derived coverage."""
    if prediction.ndim != 2 or target.ndim != 2 or prediction.shape != target.shape:
        raise ValueError(
            f"Expected equally sized 2-D prediction/target masks; got "
            f"{tuple(prediction.shape)} and {tuple(target.shape)}."
        )
    total_pixels = int(target.numel())
    if total_pixels <= 0:
        raise ValueError("Encountered an empty GT mask tensor.")

    pred_mask = prediction == 1
    target_mask = target == 1
    pred_count = int(pred_mask.sum().item())
    target_count = int(target_mask.sum().item())
    intersection = int((pred_mask & target_mask).sum().item())
    false_positive = int((pred_mask & ~target_mask).sum().item())
    false_negative = int((~pred_mask & target_mask).sum().item())

    pred_coverage = 100.0 * pred_count / total_pixels
    gt_coverage = 100.0 * target_count / total_pixels
    coverage_error = pred_coverage - gt_coverage
    image_type = "corrosion" if target_count > 0 else "background_only"

    result: Dict[str, Any] = {
        "image_type": image_type,
        "gt_coverage_pct": float(gt_coverage),
        "pred_coverage_pct": float(pred_coverage),
        "coverage_error_pp": float(coverage_error),
        "absolute_coverage_error_pp": float(abs(coverage_error)),
        "ground_truth_corrosion_pixels": target_count,
        "predicted_corrosion_pixels": pred_count,
        "intersection_pixels": intersection,
        "false_positive_pixels": false_positive,
        "false_negative_pixels": false_negative,
        "pixel_accuracy": float((prediction == target).float().mean().item()),
        "clean_image_false_positive": bool(target_count == 0 and pred_count > 0),
        "dice": np.nan,
        "iou": np.nan,
        "precision": np.nan,
        "recall": np.nan,
    }
    # As in the existing CV/LOCO evaluators, overlap metrics are reported only
    # when the actual ground-truth mask contains at least one corrosion pixel.
    if target_count > 0:
        eps = 1e-7
        union = pred_count + target_count - intersection
        result["dice"] = float(2.0 * intersection / (pred_count + target_count + eps))
        result["iou"] = float(intersection / (union + eps))
        result["precision"] = float(intersection / (pred_count + eps))
        result["recall"] = float(intersection / (target_count + eps))
    return result


def load_model_for_checkpoint(
    held_out_level: str,
    fold_index: int,
    checkpoint_path: Path,
    device: torch.device,
    expected_fold: Dict[str, Any],
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load and strictly verify a checkpoint from the LODO trainer."""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must be a dictionary: {checkpoint_path}")
    state_dict = checkpoint.get("model")
    if not isinstance(state_dict, dict) or not state_dict:
        raise KeyError(f"Checkpoint has no non-empty 'model' state_dict: {checkpoint_path}")

    expected_metadata = {
        "training_objective": EXPECTED_TRAINING_OBJECTIVE,
        "num_labels": 2,
        "protocol": EXPECTED_PROTOCOL,
        "held_out_defect_level": held_out_level,
        "fold_index": fold_index,
        "fold_number": fold_index + 1,
        "checkpoint_selection": EXPECTED_CHECKPOINT_SELECTION,
    }
    for key, expected in expected_metadata.items():
        observed = checkpoint.get(key)
        if observed != expected:
            raise ValueError(
                f"Checkpoint metadata mismatch for {key}: expected {expected!r}, "
                f"found {observed!r} in {checkpoint_path}."
            )

    configured_model_name = str(MODEL_CONFIGS.get("segformer", {}).get("model_name", "nvidia/mit-b0"))
    checkpoint_model_name = str(checkpoint.get("model_name", ""))
    if not checkpoint_model_name or checkpoint_model_name != configured_model_name:
        raise ValueError(
            "Model architecture mismatch between configs and checkpoint: "
            f"configs={configured_model_name!r}, checkpoint={checkpoint_model_name!r}."
        )

    for checkpoint_key, split_key in (
        ("train_base_ids", "train"),
        ("val_base_ids", "val"),
        ("test_base_ids", "test"),
    ):
        checkpoint_bases = set(checkpoint.get(checkpoint_key, []))
        split_bases = set(expected_fold["base_ids"][split_key])
        if checkpoint_bases != split_bases:
            raise ValueError(
                f"Checkpoint {checkpoint_key} do not match the LODO split JSON. "
                f"Checkpoint={sorted(checkpoint_bases)}, split={sorted(split_bases)}."
            )

    epoch = int(checkpoint.get("epoch", -1))
    best_val_loss = float(checkpoint.get("best_val_loss", float("nan")))
    if epoch < 1 or not math.isfinite(best_val_loss):
        raise ValueError(
            f"Checkpoint has invalid epoch/best_val_loss metadata: epoch={epoch}, "
            f"best_val_loss={best_val_loss}."
        )

    try:
        model_config = SegformerConfig.from_pretrained(
            configured_model_name,
            local_files_only=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load cached SegFormer config for {configured_model_name!r}. "
            "The config must be available locally from the training environment."
        ) from exc
    model_config.num_labels = 2
    model_config.id2label = {0: "background", 1: "corrosion"}
    model_config.label2id = {"background": 0, "corrosion": 1}
    model = SegformerForSemanticSegmentation(model_config)

    if any(str(key).startswith("module.") for key in state_dict):
        raise ValueError("Checkpoint state_dict contains an unexpected DDP 'module.' prefix.")
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    checkpoint_info = {
        "checkpoint_protocol": str(checkpoint["protocol"]),
        "checkpoint_held_out_defect_level": str(checkpoint["held_out_defect_level"]),
        "checkpoint_fold_index_zero_based": int(checkpoint["fold_index"]),
        "checkpoint_fold_number": int(checkpoint["fold_number"]),
        "checkpoint_epoch": epoch,
        "checkpoint_best_val_loss": best_val_loss,
        "checkpoint_val_dice_at_best_loss": (
            float(checkpoint["val_dice_at_best_loss"])
            if checkpoint.get("val_dice_at_best_loss") is not None else None
        ),
        "checkpoint_selection": str(checkpoint["checkpoint_selection"]),
        "checkpoint_training_objective": str(checkpoint["training_objective"]),
        "checkpoint_model_name": checkpoint_model_name,
        "checkpoint_seed": int(checkpoint["seed"]) if checkpoint.get("seed") is not None else None,
        "checkpoint_world_size": int(checkpoint["world_size"]) if checkpoint.get("world_size") is not None else None,
        "checkpoint_per_gpu_batch_size": int(checkpoint["per_gpu_batch_size"]) if checkpoint.get("per_gpu_batch_size") is not None else None,
        "checkpoint_learning_rate": float(checkpoint["learning_rate"]) if checkpoint.get("learning_rate") is not None else None,
        "checkpoint_weight_decay": float(checkpoint["weight_decay"]) if checkpoint.get("weight_decay") is not None else None,
        "checkpoint_validation_batchnorm_synced": bool(
            checkpoint.get("validation_batchnorm_buffers_synced_from_rank0", False)
        ),
    }
    print(
        f"Checkpoint verified | held-out level={held_out_level} | epoch={epoch} | "
        f"best val loss={best_val_loss:.6f} | model={checkpoint_model_name}"
    )
    return model, checkpoint_info


def evaluate_one_fold(
    held_out_level: str,
    validated_fold: Dict[str, Any],
    checkpoint_dir: Path,
    output_root: Path,
    device: torch.device,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    fold_index = int(validated_fold["fold_index"])
    fold = validated_fold["fold"]
    test_data = fold["test"]
    checkpoint_path = checkpoint_dir / f"segformer_lodo_{held_out_level}" / "best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Missing LODO checkpoint: {checkpoint_path}. Expected output from "
            "train_segformer_lodo_ddp_checked_final.py."
        )

    print(f"\nDevice: {device} | Model: SegFormer | Held-out defect level: {held_out_level}")
    print(f"Checkpoint: {checkpoint_path}")
    model, checkpoint_info = load_model_for_checkpoint(
        held_out_level, fold_index, checkpoint_path, device, validated_fold
    )

    test_dataset = CorrosionDataset(
        test_data["images"],
        test_data["masks"],
        transform=get_val_transform(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    records: List[Dict[str, Any]] = []
    sample_offset = 0
    with torch.inference_mode():
        for images, masks in tqdm(test_loader, desc=f"Eval SegFormer LODO {held_out_level}"):
            images = images.to(device, non_blocking=True)
            targets = prepare_masks(masks, device)
            outputs = model(pixel_values=images)
            logits = outputs.logits
            if logits.shape[-2:] != targets.shape[-2:]:
                logits = F.interpolate(
                    logits,
                    size=targets.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            predictions = torch.argmax(logits, dim=1)

            for prediction, target in zip(predictions, targets):
                if sample_offset >= len(test_data["specimens"]):
                    raise RuntimeError(f"LODO {held_out_level}: DataLoader returned extra samples.")
                specimen_id = str(test_data["specimens"][sample_offset])
                base_id = get_base_id(specimen_id)
                coating, specimen_level = split_base_id(base_id)
                metrics = calculate_image_metrics(prediction, target)
                record: Dict[str, Any] = {
                    "fold": fold_index + 1,
                    "held_out_defect_level": held_out_level,
                    "specimen_id": specimen_id,
                    "base_id": base_id,
                    "coating": coating,
                    "specimen_defect_level": specimen_level,
                    "image_path": str(test_data["images"][sample_offset]),
                    "mask_path": str(test_data["masks"][sample_offset]),
                    **metrics,
                }
                records.append(record)
                sample_offset += 1

    if sample_offset != len(test_data["specimens"]):
        raise RuntimeError(
            f"LODO {held_out_level}: evaluated {sample_offset} images, "
            f"but split contains {len(test_data['specimens'])}."
        )

    per_image = pd.DataFrame(records)
    corrosion = per_image.loc[per_image["image_type"] == "corrosion"]
    background = per_image.loc[per_image["image_type"] == "background_only"]
    if corrosion.empty:
        raise RuntimeError(f"LODO {held_out_level}: no corrosion-containing test images found.")
    if len(background) != EXPECTED_BACKGROUND_COUNTS["test"]:
        raise RuntimeError(
            f"LODO {held_out_level}: expected {EXPECTED_BACKGROUND_COUNTS['test']} \
background-only GT masks, found {len(background)}."
        )

    summary: Dict[str, Any] = {
        "fold": fold_index + 1,
        "held_out_defect_level": held_out_level,
        "n_test_specimens": len(validated_fold["base_ids"]["test"]),
        "n_total": int(len(per_image)),
        "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
        "n_background_false_positive_images": int(background["clean_image_false_positive"].sum()),
        "background_false_positive_image_rate_pct": float(
            background["clean_image_false_positive"].mean() * 100.0
        ),
        "dice_corroded_image_mean": float(corrosion["dice"].mean()),
        "iou_corroded_image_mean": float(corrosion["iou"].mean()),
        "precision_corroded_image_mean": float(corrosion["precision"].mean()),
        "recall_corroded_image_mean": float(corrosion["recall"].mean()),
        "coverage_mae_all_image_mean_pp": float(per_image["absolute_coverage_error_pp"].mean()),
        "coverage_bias_all_image_mean_pp": float(per_image["coverage_error_pp"].mean()),
        **checkpoint_info,
    }

    fold_output_dir = output_root / f"lodo_{held_out_level}"
    fold_output_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = fold_output_dir / "eval_per_image.csv"
    summary_path = fold_output_dir / "eval_summary.json"
    per_image.to_csv(per_image_path, index=False)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"\n--- SegFormer LODO | held-out defect level {held_out_level} ---")
    print(
        f"Test images: {summary['n_total']} total | {summary['n_corroded']} corrosion | "
        f"{summary['n_background']} background-only"
    )
    for metric in ("dice", "iou", "precision", "recall"):
        print(
            f"{metric.capitalize():<10}: "
            f"{summary[f'{metric}_corroded_image_mean'] * 100.0:.2f}% (corrosion images)"
        )
    print(f"Coverage MAE : {summary['coverage_mae_all_image_mean_pp']:.4f} pp (all images)")
    print(f"Coverage bias: {summary['coverage_bias_all_image_mean_pp']:+.4f} pp (all images)")
    print(f"Background FP: {summary['n_background_false_positive_images']}/{summary['n_background']} images")
    print(f"Per-image CSV saved: {per_image_path}")
    return summary, per_image


def mean_sample_sd(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
    finite = np.asarray([float(value) for value in values if value is not None and np.isfinite(float(value))], dtype=float)
    if finite.size == 0:
        return None, None
    return float(finite.mean()), float(finite.std(ddof=1)) if finite.size > 1 else 0.0


def build_overall_summary(
    fold_summaries: List[Dict[str, Any]],
    all_per_image: pd.DataFrame,
    selected_levels: List[str],
) -> Dict[str, Any]:
    corrosion = all_per_image.loc[all_per_image["image_type"] == "corrosion"]
    background = all_per_image.loc[all_per_image["image_type"] == "background_only"]
    missing_levels = [level for level in DEFECT_LEVELS if level not in selected_levels]
    complete = len(selected_levels) == len(DEFECT_LEVELS) and not missing_levels
    overall: Dict[str, Any] = {
        "protocol": "Leave-One-Defect-Level-Out (LODO)",
        "n_folds_expected": len(DEFECT_LEVELS),
        "n_folds_evaluated": len(fold_summaries),
        "complete_5fold_lodo": bool(complete),
        "evaluated_defect_levels": list(selected_levels),
        "missing_defect_levels": missing_levels,
        "n_total": int(len(all_per_image)),
        "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
        "n_background_false_positive_images": int(background["clean_image_false_positive"].sum()) if not background.empty else 0,
        "background_false_positive_image_rate_pct": (
            float(background["clean_image_false_positive"].mean() * 100.0)
            if not background.empty else None
        ),
        "fold_image_counts": {
            str(result["held_out_defect_level"]): {
                "total": int(result["n_total"]),
                "corrosion": int(result["n_corroded"]),
                "background_only": int(result["n_background"]),
            }
            for result in fold_summaries
        },
    }

    for metric in ("dice", "iou", "precision", "recall"):
        fold_mean, fold_sd = mean_sample_sd(
            [result[f"{metric}_corroded_image_mean"] for result in fold_summaries]
        )
        overall[f"{metric}_macro_mean_across_defect_levels_pct"] = (
            fold_mean * 100.0 if fold_mean is not None else None
        )
        overall[f"{metric}_macro_sd_between_defect_levels_pp"] = (
            fold_sd * 100.0 if fold_sd is not None else None
        )
        overall[f"{metric}_imagewise_mean_corroded_pct"] = (
            float(corrosion[metric].mean() * 100.0) if not corrosion.empty else None
        )

    for metric, source_key, column in (
        ("coverage_mae", "coverage_mae_all_image_mean_pp", "absolute_coverage_error_pp"),
        ("coverage_bias", "coverage_bias_all_image_mean_pp", "coverage_error_pp"),
    ):
        mean_value, sd_value = mean_sample_sd([result[source_key] for result in fold_summaries])
        overall[f"{metric}_macro_mean_across_defect_levels_pp"] = mean_value
        overall[f"{metric}_macro_sd_between_defect_levels_pp"] = sd_value
        overall[f"{metric}_imagewise_mean_all_images_pp"] = (
            float(all_per_image[column].mean()) if not all_per_image.empty else None
        )

    if complete:
        observed = {
            "total": overall["n_total"],
            "corrosion": overall["n_corroded"],
            "background_only": overall["n_background"],
        }
        expected = {
            "total": EXPECTED_TOTAL_IMAGES,
            "corrosion": EXPECTED_CORROSION_IMAGES,
            "background_only": EXPECTED_BACKGROUND_IMAGES,
        }
        if observed != expected:
            raise RuntimeError(f"Completed LODO evaluation expected {expected}, observed {observed}.")
    return overall


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SegFormer checkpoints from the five-fold LODO training run."
    )
    parser.add_argument(
        "--defect-levels",
        nargs="+",
        choices=DEFECT_LEVELS,
        default=list(DEFECT_LEVELS),
        help="Held-out defect levels to evaluate; default evaluates all five.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(DEFAULT_CHECKPOINT_DIR),
        help="Output root created by train_segformer_lodo_ddp_checked_final.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Separate directory for evaluation CSV/JSON outputs.",
    )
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

    checkpoint_dir = resolve_output_path(args.checkpoint_dir)
    output_root = resolve_output_path(args.output_dir)

    # Validate all five split JSON folds and all image/mask paths before loading
    # any checkpoint, even when only a subset of levels is requested.
    validated_folds, metadata, split_audit = load_and_validate_all_splits()
    validate_run_config(checkpoint_dir)

    expected_model = str(MODEL_CONFIGS.get("segformer", {}).get("model_name", "nvidia/mit-b0"))
    if not expected_model:
        raise ValueError("configs.MODEL_CONFIGS['segformer']['model_name'] is empty.")

    checkpoint_paths = {
        level: checkpoint_dir / f"segformer_lodo_{level}" / "best.pth"
        for level in selected_levels
    }
    missing_checkpoints = [path for path in checkpoint_paths.values() if not path.is_file()]
    if missing_checkpoints:
        raise FileNotFoundError(
            "Missing SegFormer LODO checkpoint(s):\n"
            + "\n".join(str(path) for path in missing_checkpoints)
        )

    # If the run manifest records selected levels, ensure requested checkpoints
    # belong to that training run rather than an unrelated output directory.
    manifest_path = checkpoint_dir / RUN_CONFIG_FILENAME
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        trained_levels = manifest.get("selected_defect_levels_for_this_run")
        if trained_levels is not None:
            unlisted = set(selected_levels) - set(map(str, trained_levels))
            if unlisted:
                raise ValueError(
                    "Requested evaluation levels are not listed in the training manifest: "
                    f"{sorted(unlisted)}."
                )

    print("\nSegFormer LODO evaluation preflight passed.")
    print(f"Project root: {BASE_DIR}")
    print(f"Metadata: {METADATA_FILE}")
    print(f"Split JSON: {COMBINED_SPLIT_PATH}")
    print(f"Split audit: {json.dumps(split_audit, ensure_ascii=False)}")
    print(f"Checkpoint directory: {checkpoint_dir}")
    print(f"Evaluation output directory: {output_root}")
    print(f"Device: {device}")
    print(f"Held-out defect levels: {selected_levels}")

    output_root.mkdir(parents=True, exist_ok=True)
    fold_summaries: List[Dict[str, Any]] = []
    per_image_frames: List[pd.DataFrame] = []
    for level in selected_levels:
        result, per_image = evaluate_one_fold(
            held_out_level=level,
            validated_fold=validated_folds[level],
            checkpoint_dir=checkpoint_dir,
            output_root=output_root,
            device=device,
        )
        fold_summaries.append(result)
        per_image_frames.append(per_image)

    if not per_image_frames:
        raise RuntimeError("No LODO folds were evaluated.")
    all_per_image = pd.concat(per_image_frames, ignore_index=True)
    duplicate_ids = all_per_image.loc[
        all_per_image["specimen_id"].duplicated(keep=False), "specimen_id"
    ].tolist()
    if duplicate_ids:
        raise RuntimeError(
            "Duplicate image-level IDs found across selected LODO test folds: "
            f"{duplicate_ids[:10]}"
        )

    overall = build_overall_summary(fold_summaries, all_per_image, selected_levels)
    summary_df = pd.DataFrame(fold_summaries)
    per_image_path = output_root / "segformer_lodo_all_per_image.csv"
    fold_summary_path = output_root / "segformer_lodo_summary.csv"
    overall_path = output_root / "segformer_lodo_overall_summary.json"
    complete_summary_path = output_root / "segformer_lodo_evaluation_summary.json"

    all_per_image.to_csv(per_image_path, index=False)
    summary_df.to_csv(fold_summary_path, index=False)
    complete_payload = {
        "protocol": "Leave-One-Defect-Level-Out (LODO)",
        "checkpoint_dir": str(checkpoint_dir),
        "evaluation_output_dir": str(output_root),
        "evaluated_defect_levels": selected_levels,
        "split_audit": split_audit,
        "overall": overall,
        "fold_results": fold_summaries,
    }
    for path, payload in (
        (overall_path, overall),
        (complete_summary_path, complete_payload),
    ):
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)

    print("\n" + "=" * 78)
    print("SegFormer – LODO SUMMARY")
    print("=" * 78)
    print(
        f"Folds evaluated: {overall['n_folds_evaluated']}/{overall['n_folds_expected']} | "
        f"Complete: {overall['complete_5fold_lodo']}"
    )
    print(
        f"Images: {overall['n_total']} total | {overall['n_corroded']} corrosion | "
        f"{overall['n_background']} background-only"
    )
    print("\nMacro mean ± sample SD across held-out defect levels (%):")
    for metric in ("dice", "iou", "precision", "recall"):
        mean_value = overall[f"{metric}_macro_mean_across_defect_levels_pct"]
        sd_value = overall[f"{metric}_macro_sd_between_defect_levels_pp"]
        if mean_value is not None:
            print(f"  {metric.capitalize():<10}: {mean_value:.2f} ± {sd_value:.2f}%")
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
        if macro_mean is not None:
            sign = "+" if metric == "coverage_bias" else ""
            print(f"  {metric}: macro {macro_mean:{sign}.4f} ± {macro_sd:.4f} pp | image-wise {imagewise:{sign}.4f} pp")
    if overall["n_background"]:
        print(
            f"Background-only false-positive images: {overall['n_background_false_positive_images']}/"
            f"{overall['n_background']} ({overall['background_false_positive_image_rate_pct']:.2f}%)"
        )

    print("\nSaved outputs:")
    print(f"  Per-level folders: {output_root}")
    print(f"  Combined per-image CSV: {per_image_path}")
    print(f"  Per-fold summary CSV: {fold_summary_path}")
    print(f"  Overall summary JSON: {overall_path}")
    print(f"  Complete evaluation JSON: {complete_summary_path}")


if __name__ == "__main__":
    main()
