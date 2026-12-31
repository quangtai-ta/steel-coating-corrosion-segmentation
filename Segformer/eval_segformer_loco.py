"""Evaluate SegFormer LOCO checkpoints for the four held-out coatings.

This evaluator is designed to be consistent with the UNet++ / DeepLabV3+ /
Mask2Former LOCO evaluators used in this project:
- Uses the exact image/mask order stored in each LOCO JSON split.
- Validates specimen-level separation and the four-fold test partition.
- Computes per-image foreground metrics only for corrosion-containing images.
- Evaluates background-only images separately using the actual GT masks.
- Computes coverage MAE and signed bias on all test images, including the
  five background-only images in each held-out coating.
- Reports image-wise means and macro statistics across held-out coatings.
- Loads checkpoints from the established four-folder layout (default: SAVE_DIR/segformer_loco_<coating>/best.pth).
- Supports original legacy checkpoint metadata and the corrected trainer metadata; model weights are always loaded strictly.

Run from the SegFormer folder or the project root:
    python eval_segformer_loco_checked_final.py
    python eval_segformer_loco_checked_final.py --coatings 1F 2U 3S 4C
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import SegformerConfig, SegformerForSemanticSegmentation


def find_project_root() -> Path:
    """Find the project root whether this script is in the root or a model folder."""
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        has_utils = (candidate / "shared_utils").is_dir()
        has_config = (candidate / "configs.py").is_file() or (candidate / "configs").is_dir()
        if has_utils and has_config:
            return candidate
    raise FileNotFoundError(
        "Could not locate the project root. Expected an ancestor containing "
        "'shared_utils/' and 'configs.py' (or 'configs/')."
    )


BASE_DIR = find_project_root()
sys.path.insert(0, str(BASE_DIR))

from configs import METADATA_PATH, SAVE_DIR, DEVICE, MODEL_CONFIGS  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402
from shared_utils.augmentation import get_val_transform  # noqa: E402


COATINGS = ("1F", "2U", "3S", "4C")
EXPECTED_TOTAL_IMAGES = 526
EXPECTED_TOTAL_CORROSION_IMAGES = 506
EXPECTED_TOTAL_BACKGROUND_IMAGES = 20
EXPECTED_BASE_COUNTS = {"train": 12, "val": 3, "test": 5}
EXPECTED_IMAGE_COUNTS = {
    "1F": {"train": 320, "val": 79, "test": 127},
    "2U": {"train": 334, "val": 61, "test": 131},
    "3S": {"train": 311, "val": 79, "test": 136},
    "4C": {"train": 332, "val": 62, "test": 132},
}
EXPECTED_BACKGROUND_PER_PARTITION = {"train": 12, "val": 3, "test": 5}
DATASET_DIR = BASE_DIR / "dataset"
SPLIT_DIR = DATASET_DIR / "loco_splits"


def resolve_project_setting(value: Any) -> Path:
    """Resolve a config path; relative paths are anchored at the project root."""
    path = Path(str(value))
    return path if path.is_absolute() else BASE_DIR / path


METADATA_FILE = resolve_project_setting(METADATA_PATH)
SAVE_ROOT = resolve_project_setting(SAVE_DIR)
DEFAULT_CHECKPOINT_DIR = SAVE_ROOT
DEFAULT_OUTPUT_DIR = SAVE_ROOT / "segformer_loco_evaluation"
RUN_CONFIG_FILENAME = "segformer_loco_checked_final_run_config.json"
EXPECTED_TRAINING_OBJECTIVE = "pixelwise_cross_entropy"
EXPECTED_CHECKPOINT_SELECTION = "lowest_sample_weighted_validation_loss_all_images"


def get_base_id(image_specimen_id: str) -> str:
    """Convert an image-level ID to its physical base-specimen ID.

    Handles both forms found in the split JSONs:
      coating-defect_level-cycle[...]
      coating-0-0-suffix, where suffix maps to a nominal defect level.
    """
    parts = str(image_specimen_id).strip().split("-")
    if len(parts) < 3:
        raise ValueError(f"Invalid image-level specimen_id: {image_specimen_id!r}")

    coating = parts[0]
    defect_level = parts[1]
    if defect_level == "0":
        if len(parts) < 4:
            raise ValueError(
                f"Background-style ID has no mapping suffix: {image_specimen_id!r}"
            )
        suffix_to_level = {"A": "0.03", "B": "0.1", "C": "0.3", "D": "1", "E": "3"}
        suffix = parts[3]
        if suffix not in suffix_to_level:
            raise ValueError(
                f"Unknown defect-level suffix {suffix!r} in {image_specimen_id!r}"
            )
        defect_level = suffix_to_level[suffix]

    return f"{coating}-{defect_level}"


def basename(value: Any) -> str:
    return str(value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def resolve_dataset_path(value: Any) -> Path:
    """Resolve JSON/metadata paths without assuming a particular working directory."""
    path = Path(str(value).strip())
    if path.is_absolute():
        return path

    candidates = (BASE_DIR / path, DATASET_DIR / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # The project convention stores paths such as 'images/xxx.png'.
    return DATASET_DIR / path


def load_loco_split(coating: str) -> Dict[str, Any]:
    split_path = SPLIT_DIR / f"loco_{coating}.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"LOCO split JSON not found: {split_path}")

    with split_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, list) or len(payload) != 1:
        raise ValueError(
            f"{split_path.name}: expected a JSON list containing exactly one fold."
        )

    fold = payload[0]
    image_ids_by_part: Dict[str, set] = {}
    base_ids_by_part: Dict[str, set] = {}
    all_ids: List[str] = []
    all_images: List[str] = []
    all_masks: List[str] = []

    for part in ("train", "val", "test"):
        if part not in fold:
            raise KeyError(f"{split_path.name}: missing '{part}' section.")

        section = fold[part]
        required = ("base_ids", "specimens", "images", "masks", "rust_percentages")
        missing = [key for key in required if key not in section]
        if missing:
            raise KeyError(f"{split_path.name}/{part}: missing keys {missing}.")

        for key in required:
            if not isinstance(section[key], list):
                raise TypeError(f"{split_path.name}/{part}/{key} must be a list.")

        # base_ids are physical specimens; the other four arrays are image-level.
        aligned_keys = ("specimens", "images", "masks", "rust_percentages")
        lengths = {key: len(section[key]) for key in aligned_keys}
        if len(set(lengths.values())) != 1 or not next(iter(lengths.values())):
            raise ValueError(
                f"{split_path.name}/{part}: image-level arrays are not aligned: {lengths}"
            )

        specimens = [str(x).strip() for x in section["specimens"]]
        images = [str(x).strip() for x in section["images"]]
        masks = [str(x).strip() for x in section["masks"]]
        declared_base_ids_list = [str(x).strip() for x in section["base_ids"]]

        if len(specimens) != len(set(specimens)):
            raise ValueError(f"{split_path.name}/{part}: duplicate image-level specimen IDs.")
        if len(images) != len(set(images)):
            raise ValueError(f"{split_path.name}/{part}: duplicate image paths.")
        if len(masks) != len(set(masks)):
            raise ValueError(f"{split_path.name}/{part}: duplicate mask paths.")
        if len(declared_base_ids_list) != len(set(declared_base_ids_list)):
            raise ValueError(f"{split_path.name}/{part}: duplicate base_ids.")

        declared_base_ids = set(declared_base_ids_list)
        derived_base_ids = {get_base_id(x) for x in specimens}
        if derived_base_ids != declared_base_ids:
            raise ValueError(
                f"{split_path.name}/{part}: base_ids do not match image-level specimen IDs."
            )

        if len(declared_base_ids) != EXPECTED_BASE_COUNTS[part]:
            raise ValueError(
                f"{split_path.name}/{part}: expected {EXPECTED_BASE_COUNTS[part]} "
                f"physical specimens, found {len(declared_base_ids)}."
            )
        if len(images) != EXPECTED_IMAGE_COUNTS[coating][part]:
            raise ValueError(
                f"{split_path.name}/{part}: expected {EXPECTED_IMAGE_COUNTS[coating][part]} "
                f"images, found {len(images)}."
            )

        # Do not infer background-only status from specimen_id strings. The
        # split JSON contains IDs such as '1F-0.03-0'; whether a mask is empty
        # must be determined from the actual ground-truth mask during evaluation.
        image_ids_by_part[part] = set(specimens)
        base_ids_by_part[part] = declared_base_ids
        all_ids.extend(specimens)
        all_images.extend(images)
        all_masks.extend(masks)

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if image_ids_by_part[left] & image_ids_by_part[right]:
            raise ValueError(f"{split_path.name}: image-level ID overlap between {left} and {right}.")
        if base_ids_by_part[left] & base_ids_by_part[right]:
            raise ValueError(f"{split_path.name}: physical specimen leakage between {left} and {right}.")

    if len(all_ids) != EXPECTED_TOTAL_IMAGES or len(set(all_ids)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: expected 526 unique image-level IDs.")
    if len(set(all_images)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: expected 526 unique image paths.")
    if len(set(all_masks)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: expected 526 unique mask paths.")

    # Verify that the held-out coating is absent from train/validation and is
    # the only coating represented among physical test specimens.
    for part in ("train", "val"):
        if any(base.split("-", 1)[0] == coating for base in base_ids_by_part[part]):
            raise ValueError(f"{split_path.name}: held-out coating leaked into {part}.")
    if any(base.split("-", 1)[0] != coating for base in base_ids_by_part["test"]):
        raise ValueError(f"{split_path.name}: test contains a non-held-out coating.")

    # Confirm image/mask pairs are aligned by basename.
    for image_path, mask_path in zip(fold["test"]["images"], fold["test"]["masks"]):
        if basename(image_path) != basename(mask_path):
            raise ValueError(
                f"{split_path.name}: image/mask filename mismatch: {image_path} vs {mask_path}"
            )

    return fold


def validate_all_splits() -> Dict[str, Dict[str, Any]]:
    folds = {coating: load_loco_split(coating) for coating in COATINGS}

    seen_test_ids = set()
    seen_test_images = set()
    for coating, fold in folds.items():
        test_ids = {str(x).strip() for x in fold["test"]["specimens"]}
        test_images = {str(x).strip() for x in fold["test"]["images"]}
        if seen_test_ids & test_ids:
            raise ValueError(f"LOCO test IDs overlap at held-out coating {coating}.")
        if seen_test_images & test_images:
            raise ValueError(f"LOCO test image paths overlap at held-out coating {coating}.")
        seen_test_ids.update(test_ids)
        seen_test_images.update(test_images)

    if len(seen_test_ids) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(
            f"Four LOCO test sets should partition 526 image IDs; found {len(seen_test_ids)}."
        )
    if len(seen_test_images) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(
            f"Four LOCO test sets should partition 526 image paths; found {len(seen_test_images)}."
        )

    print("LOCO split validation passed: four held-out test sets partition all 526 images.")
    return folds


def validate_metadata_and_files(folds: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    metadata_path = METADATA_FILE
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata.csv not found: {metadata_path}")

    metadata = pd.read_csv(metadata_path)
    required = {"specimen_id", "image_path", "mask_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing columns: {sorted(missing)}")
    if len(metadata) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"Expected 526 metadata rows, found {len(metadata)}.")
    if metadata[list(required)].isna().any().any():
        raise ValueError("metadata.csv contains missing specimen_id/image_path/mask_path values.")

    metadata = metadata.copy()
    metadata["specimen_id"] = metadata["specimen_id"].astype(str).str.strip()
    if metadata["specimen_id"].duplicated().any():
        raise ValueError("metadata.csv contains duplicate specimen_id values.")
    metadata_by_id = metadata.set_index("specimen_id")

    all_ids = set()
    all_paths = set()
    for coating, fold in folds.items():
        for part in ("train", "val", "test"):
            section = fold[part]
            for specimen_id, image_path, mask_path in zip(
                section["specimens"], section["images"], section["masks"]
            ):
                specimen_id = str(specimen_id).strip()
                if specimen_id not in metadata_by_id.index:
                    raise ValueError(f"{specimen_id} is absent from metadata.csv.")
                row = metadata_by_id.loc[specimen_id]
                if basename(row["image_path"]) != basename(image_path):
                    raise ValueError(f"Image path mismatch for {specimen_id} in {coating}/{part}.")
                if basename(row["mask_path"]) != basename(mask_path):
                    raise ValueError(f"Mask path mismatch for {specimen_id} in {coating}/{part}.")
                all_ids.add(specimen_id)
                all_paths.update((str(image_path), str(mask_path)))

    if all_ids != set(metadata["specimen_id"]):
        raise ValueError("LOCO JSON image IDs do not match the 526 metadata IDs.")

    missing_files = []
    for value in sorted(all_paths):
        resolved = resolve_dataset_path(value)
        if not resolved.is_file():
            missing_files.append(str(resolved))
            if len(missing_files) >= 10:
                break
    if missing_files:
        raise FileNotFoundError(
            "Some image/mask files referenced by the LOCO JSONs were not found. "
            "First missing paths:\n" + "\n".join(missing_files)
        )

    print(
        f"Metadata/file preflight passed: {len(metadata)} rows, "
        f"{metadata['specimen_id'].nunique()} unique image IDs; all referenced files exist."
    )
    return metadata


def prepare_masks(masks: torch.Tensor, device: torch.device) -> torch.Tensor:
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3:
        raise ValueError(
            f"Expected masks with shape (B,H,W) or (B,1,H,W), got {tuple(masks.shape)}"
        )
    masks = masks.to(device=device, dtype=torch.long, non_blocking=True)
    unique_values = torch.unique(masks)
    if not torch.all((unique_values == 0) | (unique_values == 1)):
        raise ValueError(
            f"Ground-truth masks must be binary 0/1; found values {unique_values.tolist()}"
        )
    return masks


def calculate_image_metrics(prediction: torch.Tensor, target: torch.Tensor) -> Dict[str, Any]:
    """Calculate foreground metrics and mask-derived coverage for one image."""
    if prediction.ndim != 2 or target.ndim != 2:
        raise ValueError(
            f"Expected 2D prediction/target, got {tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction/GT size mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}"
        )
    total_pixels = int(target.numel())
    if total_pixels <= 0:
        raise ValueError("Encountered an empty mask tensor with zero pixels.")

    pred_mask = prediction == 1
    target_mask = target == 1

    pred_count = int(pred_mask.sum().item())
    target_count = int(target_mask.sum().item())
    intersection = int((pred_mask & target_mask).sum().item())
    false_positive_pixels = int((pred_mask & ~target_mask).sum().item())
    false_negative_pixels = int((~pred_mask & target_mask).sum().item())

    pred_coverage = 100.0 * pred_count / total_pixels
    gt_coverage = 100.0 * target_count / total_pixels
    image_type = "corrosion" if target_count > 0 else "background_only"

    result: Dict[str, Any] = {
        "image_type": image_type,
        "gt_coverage_pct": gt_coverage,
        "pred_coverage_pct": pred_coverage,
        "coverage_error_pp": pred_coverage - gt_coverage,
        "absolute_coverage_error_pp": abs(pred_coverage - gt_coverage),
        "ground_truth_corrosion_pixels": target_count,
        "predicted_corrosion_pixels": pred_count,
        "false_positive_pixels": false_positive_pixels,
        "false_negative_pixels": false_negative_pixels,
        "pixel_accuracy": float((prediction == target).float().mean().item()),
        "clean_image_false_positive": bool(target_count == 0 and pred_count > 0),
        "dice": np.nan,
        "iou": np.nan,
        "precision": np.nan,
        "recall": np.nan,
    }

    # Foreground overlap metrics are calculated only when the GT contains corrosion.
    if target_count > 0:
        union = pred_count + target_count - intersection
        result["dice"] = 2.0 * intersection / (pred_count + target_count + 1e-7)
        result["iou"] = intersection / (union + 1e-7)
        result["precision"] = intersection / (pred_count + 1e-7)
        result["recall"] = intersection / (target_count + 1e-7)

    return result


def load_model_for_checkpoint(
    coating: str,
    checkpoint_path: Path,
    device: torch.device,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Load either the existing legacy checkpoint or the corrected checkpoint.

    Legacy four-folder checkpoints contain `model`, `epoch`, `best_val_loss`,
    `val_dice` and `held_out_coating`, but do not contain the newer protocol
    metadata. They are accepted only after strict loading into the configured
    two-class SegFormer architecture. Corrected checkpoints must satisfy the
    full training-protocol metadata checks.
    """
    model_config = MODEL_CONFIGS.get("segformer", {})
    configured_model_name = str(model_config.get("model_name", "nvidia/mit-b0"))

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:  # Compatibility with older PyTorch versions.
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must be a dictionary: {checkpoint_path}")
    state_dict = checkpoint.get("model")
    if not isinstance(state_dict, dict) or not state_dict:
        raise KeyError(f"Checkpoint does not contain a non-empty 'model' state_dict: {checkpoint_path}")

    if str(checkpoint.get("held_out_coating", "")) != coating:
        raise ValueError(
            f"Checkpoint coating mismatch: expected {coating!r}, "
            f"found {checkpoint.get('held_out_coating')!r}."
        )

    has_objective = "training_objective" in checkpoint
    has_selection = "checkpoint_selection" in checkpoint
    if has_objective != has_selection:
        raise ValueError(
            f"{coating}: incomplete checkpoint protocol metadata. "
            "training_objective and checkpoint_selection must both be present or both absent."
        )

    if not has_objective:
        # Original four-folder trainer format. These fields were present in its
        # saved dictionaries; hyperparameters/model name were not serialized.
        required_legacy = ("epoch", "best_val_loss", "val_dice")
        missing = [key for key in required_legacy if key not in checkpoint]
        if missing:
            raise ValueError(
                f"{coating}: checkpoint is missing legacy metadata fields {missing}."
            )
        try:
            epoch_value = int(checkpoint["epoch"])
            best_val_loss = float(checkpoint["best_val_loss"])
            val_dice = float(checkpoint["val_dice"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{coating}: invalid legacy epoch/best_val_loss/val_dice metadata."
            ) from exc
        if epoch_value < 1 or not np.isfinite(best_val_loss) or not np.isfinite(val_dice):
            raise ValueError(f"{coating}: legacy checkpoint metadata contains invalid values.")
        checkpoint_protocol = "legacy_four_folder"
        checkpoint_selection = "lowest_validation_loss (legacy metadata)"
        training_objective = "pixelwise_cross_entropy (inferred from original trainer)"
    else:
        if checkpoint.get("training_objective") != EXPECTED_TRAINING_OBJECTIVE:
            raise ValueError(
                f"{coating}: expected training_objective={EXPECTED_TRAINING_OBJECTIVE!r}, "
                f"found {checkpoint.get('training_objective')!r}."
            )
        if int(checkpoint.get("num_labels", -1)) != 2:
            raise ValueError(
                f"{coating}: expected a two-class checkpoint, found num_labels="
                f"{checkpoint.get('num_labels')!r}."
            )
        if checkpoint.get("checkpoint_selection") != EXPECTED_CHECKPOINT_SELECTION:
            raise ValueError(
                "Checkpoint selection metadata does not match the corrected LOCO trainer: "
                f"expected {EXPECTED_CHECKPOINT_SELECTION!r}, "
                f"found {checkpoint.get('checkpoint_selection')!r}."
            )
        checkpoint_model_name = str(checkpoint.get("model_name", ""))
        if checkpoint_model_name != configured_model_name:
            raise ValueError(
                "Model architecture mismatch between configs and checkpoint: "
                f"configs={configured_model_name!r}, checkpoint={checkpoint_model_name!r}."
            )
        epoch_value = int(checkpoint.get("epoch", -1))
        best_val_loss = float(checkpoint.get("best_val_loss", float("nan")))
        if epoch_value < 1 or not np.isfinite(best_val_loss):
            raise ValueError(f"{coating}: corrected checkpoint has invalid epoch/loss metadata.")
        checkpoint_protocol = "corrected_checked_final"
        checkpoint_selection = str(checkpoint["checkpoint_selection"])
        training_objective = str(checkpoint["training_objective"])

    # The legacy format does not store model_name or num_labels. Reconstruct
    # from the project's configured SegFormer, set two classes, and require an
    # exact state-dict match. This prevents silent partial loading.
    checkpoint_model_name = str(checkpoint.get("model_name", configured_model_name))
    if checkpoint_model_name != configured_model_name:
        raise ValueError(
            "Model architecture mismatch between configs and checkpoint: "
            f"configs={configured_model_name!r}, checkpoint={checkpoint_model_name!r}."
        )
    try:
        config = SegformerConfig.from_pretrained(
            configured_model_name,
            local_files_only=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the cached SegFormer config for {configured_model_name!r}. "
            "The model config must be locally available for evaluation."
        ) from exc

    config.num_labels = 2
    config.id2label = {0: "background", 1: "corrosion"}
    config.label2id = {"background": 0, "corrosion": 1}
    model = SegformerForSemanticSegmentation(config)

    if all(str(key).startswith("module.") for key in state_dict):
        raise ValueError(
            "Checkpoint state_dict unexpectedly has a DistributedDataParallel 'module.' prefix."
        )
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    checkpoint_info = {
        "checkpoint_protocol": checkpoint_protocol,
        "checkpoint_epoch": int(epoch_value),
        "checkpoint_best_val_loss": float(best_val_loss),
        "checkpoint_val_dice": (
            float(checkpoint["val_dice"]) if checkpoint.get("val_dice") is not None else None
        ),
        "checkpoint_selection": checkpoint_selection,
        "checkpoint_training_objective": training_objective,
        "checkpoint_model_name": configured_model_name,
        "checkpoint_batchnorm_sync_status": checkpoint.get(
            "validation_batchnorm_buffers_synced_from_rank0", "not_recorded"
        ),
        "checkpoint_seed": int(checkpoint["seed"]) if checkpoint.get("seed") is not None else None,
        "checkpoint_world_size": int(checkpoint["world_size"]) if checkpoint.get("world_size") is not None else None,
        "checkpoint_per_gpu_batch_size": int(checkpoint["per_gpu_batch_size"]) if checkpoint.get("per_gpu_batch_size") is not None else None,
        "checkpoint_learning_rate": float(checkpoint["learning_rate"]) if checkpoint.get("learning_rate") is not None else None,
        "checkpoint_weight_decay": float(checkpoint["weight_decay"]) if checkpoint.get("weight_decay") is not None else None,
        "checkpoint_epochs_configured": int(checkpoint["epochs_configured"]) if checkpoint.get("epochs_configured") is not None else None,
        "checkpoint_patience_configured": int(checkpoint["patience_configured"]) if checkpoint.get("patience_configured") is not None else None,
    }

    print(
        f"Checkpoint verified: format={checkpoint_protocol}, held_out={coating}, "
        f"model={configured_model_name}, epoch={epoch_value}, "
        f"best_val_loss={best_val_loss:.6f}"
    )
    if checkpoint_protocol == "legacy_four_folder":
        print(
            "Note: this legacy checkpoint has no corrected-protocol selection metadata "
            "or recorded BatchNorm validation-sync flag. Any older hyperparameter fields "
            "that are present are retained in the evaluation summary; architecture and "
            "two-class weights were verified with strict=True."
        )
    return model, checkpoint_info

def evaluate_one_coating(
    coating: str,
    fold: Dict[str, Any],
    checkpoint_dir: Path,
    output_root: Path,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"DEVICE is set to {device}, but CUDA is not available.")

    test_data = fold["test"]
    checkpoint_path = checkpoint_dir / f"segformer_loco_{coating}" / "best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "Expected <checkpoint-dir>/segformer_loco_<coating>/best.pth, "
            "the established four-folder LOCO layout."
        )
    print(f"\nDevice: {device} | Model: SegFormer | Held-out coating: {coating}")
    print(f"Checkpoint: {checkpoint_path}")
    model, checkpoint_info = load_model_for_checkpoint(coating, checkpoint_path, device)

    # Use the exact ordered image/mask arrays in the LOCO JSON so each
    # prediction is associated with the correct image-level specimen ID.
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
        for images, masks in tqdm(test_loader, desc=f"Eval SegFormer LOCO {coating}"):
            images = images.to(device, non_blocking=True)
            masks = prepare_masks(masks, device)

            outputs = model(pixel_values=images)
            logits = outputs.logits
            if logits.shape[-2:] != masks.shape[-2:]:
                logits = F.interpolate(
                    logits,
                    size=masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            predictions = torch.argmax(logits, dim=1)

            for prediction, target in zip(predictions, masks):
                sample_index = sample_offset
                if sample_index >= len(test_data["images"]):
                    raise RuntimeError(f"{coating}: DataLoader returned extra test samples.")
                record = {
                    "coating_held_out": coating,
                    "specimen_id": str(test_data["specimens"][sample_index]),
                    "image_path": str(test_data["images"][sample_index]),
                    "mask_path": str(test_data["masks"][sample_index]),
                    **calculate_image_metrics(prediction, target),
                }
                records.append(record)
                sample_offset += 1

    if sample_offset != len(test_data["images"]):
        raise RuntimeError(
            f"{coating}: evaluated {sample_offset} images, "
            f"but the JSON test split contains {len(test_data['images'])}."
        )

    per_image = pd.DataFrame(records)
    corrosion = per_image[per_image["image_type"] == "corrosion"]
    background = per_image[per_image["image_type"] == "background_only"]
    if len(per_image) != EXPECTED_IMAGE_COUNTS[coating]["test"]:
        raise RuntimeError(
            f"{coating}: expected {EXPECTED_IMAGE_COUNTS[coating]['test']} test images, "
            f"found {len(per_image)}."
        )
    if len(corrosion) != EXPECTED_IMAGE_COUNTS[coating]["test"] - EXPECTED_BACKGROUND_PER_PARTITION["test"]:
        raise RuntimeError(
            f"{coating}: expected "
            f"{EXPECTED_IMAGE_COUNTS[coating]['test'] - EXPECTED_BACKGROUND_PER_PARTITION['test']} "
            f"corrosion-containing test images, found {len(corrosion)}."
        )
    if len(background) != EXPECTED_BACKGROUND_PER_PARTITION["test"]:
        raise RuntimeError(
            f"{coating}: expected exactly {EXPECTED_BACKGROUND_PER_PARTITION['test']} "
            f"background-only test images, found {len(background)} based on the GT masks."
        )

    per_image["checkpoint_protocol"] = checkpoint_info["checkpoint_protocol"]
    per_image["checkpoint_epoch"] = checkpoint_info["checkpoint_epoch"]

    summary: Dict[str, Any] = {
        "coating": coating,
        "n_total": int(len(per_image)),
        "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
        **checkpoint_info,
    }
    for metric in ("dice", "iou", "precision", "recall"):
        summary[f"{metric}_corroded_image_mean"] = float(corrosion[metric].mean())

    # Coverage metrics include all test images, even when GT coverage is zero.
    summary["coverage_mae_all_image_mean_pp"] = float(
        per_image["absolute_coverage_error_pp"].mean()
    )
    summary["coverage_bias_all_image_mean_pp"] = float(
        per_image["coverage_error_pp"].mean()
    )

    coating_output_dir = output_root / coating
    coating_output_dir.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(coating_output_dir / "eval_per_image.csv", index=False)
    with (coating_output_dir / "eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"\n--- SegFormer LOCO | held-out {coating} ---")
    print(
        f"Test images: {summary['n_total']} total | {summary['n_corroded']} corrosion | "
        f"{summary['n_background']} background-only"
    )
    for metric in ("dice", "iou", "precision", "recall"):
        print(
            f"{metric.capitalize():<10}: "
            f"{summary[f'{metric}_corroded_image_mean'] * 100.0:.2f}% "
            "(corrosion images)"
        )
    print(f"Coverage MAE : {summary['coverage_mae_all_image_mean_pp']:.4f} pp (all images)")
    print(f"Coverage bias: {summary['coverage_bias_all_image_mean_pp']:+.4f} pp (all images)")
    print(f"Per-image CSV saved: {coating_output_dir / 'eval_per_image.csv'}")
    return summary, per_image


def build_overall_summary(
    summary_df: pd.DataFrame,
    all_per_image: pd.DataFrame,
) -> Dict[str, Any]:
    """Build macro-coating and image-wise means with explicit populations."""
    corrosion = all_per_image[all_per_image["image_type"] == "corrosion"]
    background = all_per_image[all_per_image["image_type"] == "background_only"]

    overall: Dict[str, Any] = {
        "coatings_evaluated": summary_df["coating"].tolist(),
        "checkpoint_protocols_by_coating": {
            str(row["coating"]): str(row["checkpoint_protocol"])
            for _, row in summary_df.iterrows()
        },
        "checkpoint_metadata_by_coating": {
            str(row["coating"]): {
                "checkpoint_epoch": int(row["checkpoint_epoch"]),
                "checkpoint_best_val_loss": float(row["checkpoint_best_val_loss"]),
                "checkpoint_selection": str(row["checkpoint_selection"]),
                "checkpoint_batchnorm_sync_status": (
                    bool(row["checkpoint_batchnorm_sync_status"])
                    if isinstance(row["checkpoint_batchnorm_sync_status"], (bool, np.bool_))
                    else str(row["checkpoint_batchnorm_sync_status"])
                ),
                "checkpoint_seed": int(row["checkpoint_seed"]) if pd.notna(row["checkpoint_seed"]) else None,
                "checkpoint_world_size": int(row["checkpoint_world_size"]) if pd.notna(row["checkpoint_world_size"]) else None,
                "checkpoint_per_gpu_batch_size": int(row["checkpoint_per_gpu_batch_size"]) if pd.notna(row["checkpoint_per_gpu_batch_size"]) else None,
                "checkpoint_learning_rate": float(row["checkpoint_learning_rate"]) if pd.notna(row["checkpoint_learning_rate"]) else None,
                "checkpoint_weight_decay": float(row["checkpoint_weight_decay"]) if pd.notna(row["checkpoint_weight_decay"]) else None,
                "checkpoint_epochs_configured": int(row["checkpoint_epochs_configured"]) if pd.notna(row["checkpoint_epochs_configured"]) else None,
                "checkpoint_patience_configured": int(row["checkpoint_patience_configured"]) if pd.notna(row["checkpoint_patience_configured"]) else None,
            }
            for _, row in summary_df.iterrows()
        },
        "n_total": int(len(all_per_image)),
        "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
    }

    for metric in ("dice", "iou", "precision", "recall"):
        values = summary_df[f"{metric}_corroded_image_mean"].astype(float)
        overall[f"{metric}_macro_mean_across_coatings_pct"] = float(values.mean() * 100.0)
        overall[f"{metric}_macro_sd_between_coatings_pp"] = (
            float(values.std(ddof=1) * 100.0) if len(values) > 1 else 0.0
        )
        overall[f"{metric}_imagewise_mean_corroded_pct"] = (
            float(corrosion[metric].mean() * 100.0) if not corrosion.empty else None
        )

    for metric, source_column in (
        ("coverage_mae", "absolute_coverage_error_pp"),
        ("coverage_bias", "coverage_error_pp"),
    ):
        coating_values = summary_df[f"{metric}_all_image_mean_pp"].astype(float)
        overall[f"{metric}_macro_mean_across_coatings_pp"] = float(coating_values.mean())
        overall[f"{metric}_sd_between_coatings_pp"] = (
            float(coating_values.std(ddof=1)) if len(coating_values) > 1 else 0.0
        )
        overall[f"{metric}_imagewise_mean_all_images_pp"] = (
            float(all_per_image[source_column].mean()) if not all_per_image.empty else None
        )

    return overall


def validate_loco_run_config(checkpoint_dir: Path) -> None:
    """Validate the corrected-trainer manifest when one exists.

    Existing legacy checkpoints predate this manifest, so its absence is expected
    and is not treated as an error. Their checkpoint dictionaries are validated
    individually during model loading.
    """
    candidates = (checkpoint_dir / RUN_CONFIG_FILENAME,)
    config_path = next((path for path in candidates if path.is_file()), None)
    if config_path is None:
        print(
            "No corrected-trainer run manifest found; this is expected for legacy "
            "four-folder checkpoints. Each checkpoint will be validated individually."
        )
        return

    with config_path.open("r", encoding="utf-8") as handle:
        run_config = json.load(handle)
    training_config = run_config.get("training_config", {})
    expected_model_name = str(MODEL_CONFIGS.get("segformer", {}).get("model_name", "nvidia/mit-b0"))
    recorded_model_name = training_config.get("model_name")
    if recorded_model_name and str(recorded_model_name) != expected_model_name:
        raise ValueError(
            "LOCO run manifest model_name does not match configs.MODEL_CONFIGS: "
            f"manifest={recorded_model_name!r}, configs={expected_model_name!r}."
        )
    recorded_selection = training_config.get("checkpoint_selection")
    if recorded_selection and recorded_selection != EXPECTED_CHECKPOINT_SELECTION:
        raise ValueError(
            "LOCO run manifest checkpoint_selection does not match the corrected "
            f"training protocol: {recorded_selection!r}."
        )

    recorded_split_dir = run_config.get("split_directory")
    if recorded_split_dir and Path(recorded_split_dir).resolve() != SPLIT_DIR.resolve():
        raise ValueError(
            "LOCO run manifest references a different split directory: "
            f"{recorded_split_dir!r}; current evaluator uses {str(SPLIT_DIR.resolve())!r}."
        )

    recorded_metadata = run_config.get("metadata_path")
    if recorded_metadata and Path(recorded_metadata).resolve() != METADATA_FILE.resolve():
        raise ValueError(
            "LOCO run manifest references a different metadata file: "
            f"{recorded_metadata!r}; current evaluator uses {str(METADATA_FILE.resolve())!r}."
        )

    print(f"LOCO run manifest verified: {config_path}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SegFormer LOCO checkpoints in the established four-folder layout."
    )
    parser.add_argument(
        "--coatings",
        nargs="+",
        choices=COATINGS,
        default=list(COATINGS),
        help="Held-out coating(s). Defaults to all four: 1F 2U 3S 4C.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(DEFAULT_CHECKPOINT_DIR),
        help=(
            "SAVE_DIR root containing segformer_loco_1F/best.pth, "
            "segformer_loco_2U/best.pth, segformer_loco_3S/best.pth and "
            "segformer_loco_4C/best.pth."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Separate directory for evaluation CSV/JSON outputs. "
            "Defaults to <checkpoint-dir>/segformer_loco_evaluation."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected_coatings = list(dict.fromkeys(args.coatings))
    if len(selected_coatings) != len(args.coatings):
        raise ValueError("Duplicate coating names were supplied.")

    checkpoint_dir = resolve_project_setting(args.checkpoint_dir).resolve()
    output_root = (
        resolve_project_setting(args.output_dir).resolve()
        if args.output_dir
        else (checkpoint_dir / "segformer_loco_evaluation").resolve()
    )

    # Validate all four split JSONs, metadata and referenced files before loading
    # any checkpoint. The four test sets must partition the 526 images exactly.
    all_folds = validate_all_splits()
    validate_metadata_and_files(all_folds)
    validate_loco_run_config(checkpoint_dir)

    missing_checkpoints = [
        checkpoint_dir / f"segformer_loco_{coating}" / "best.pth"
        for coating in selected_coatings
        if not (checkpoint_dir / f"segformer_loco_{coating}" / "best.pth").is_file()
    ]
    if missing_checkpoints:
        raise FileNotFoundError(
            "Missing SegFormer LOCO checkpoint(s) in the established four-folder layout:\n"
            + "\n".join(str(path) for path in missing_checkpoints)
            + "\nExpected <checkpoint-dir>/segformer_loco_<coating>/best.pth."
        )

    print("\nSegFormer LOCO evaluation preflight passed.")
    print(f"Project root: {BASE_DIR}")
    print(f"Checkpoint directory: {checkpoint_dir}")
    print(f"Evaluation output directory: {output_root}")
    print(f"Coatings requested: {selected_coatings}")

    summaries: List[Dict[str, Any]] = []
    per_image_frames: List[pd.DataFrame] = []
    for coating in selected_coatings:
        summary, per_image = evaluate_one_coating(
            coating,
            all_folds[coating],
            checkpoint_dir=checkpoint_dir,
            output_root=output_root,
        )
        summaries.append(summary)
        per_image_frames.append(per_image)

    if not per_image_frames:
        raise RuntimeError("No SegFormer LOCO coatings were evaluated.")

    summary_df = pd.DataFrame(summaries)
    all_per_image = pd.concat(per_image_frames, ignore_index=True)
    duplicate_ids = all_per_image.loc[
        all_per_image["specimen_id"].duplicated(keep=False), "specimen_id"
    ].tolist()
    if duplicate_ids:
        raise RuntimeError(
            f"Duplicate image IDs found across evaluated LOCO coatings: {duplicate_ids[:10]}"
        )

    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "segformer_loco_summary.csv"
    per_image_path = output_root / "segformer_loco_all_per_image.csv"
    overall_path = output_root / "segformer_loco_overall_summary.json"
    summary_df.to_csv(summary_path, index=False)
    all_per_image.to_csv(per_image_path, index=False)

    overall = build_overall_summary(summary_df, all_per_image)
    if set(selected_coatings) == set(COATINGS):
        observed = {
            "total": overall["n_total"],
            "corrosion": overall["n_corroded"],
            "background_only": overall["n_background"],
        }
        expected = {
            "total": EXPECTED_TOTAL_IMAGES,
            "corrosion": EXPECTED_TOTAL_CORROSION_IMAGES,
            "background_only": EXPECTED_TOTAL_BACKGROUND_IMAGES,
        }
        if observed != expected:
            raise RuntimeError(
                f"Full LOCO run expected image counts {expected}, observed {observed}."
            )

    with overall_path.open("w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2, ensure_ascii=False, allow_nan=False)

    print("\n" + "=" * 76)
    print("SegFormer – LOCO SUMMARY")
    print("=" * 76)
    print(
        f"Coatings evaluated: {', '.join(overall['coatings_evaluated'])} | "
        f"Images: {overall['n_total']} total | {overall['n_corroded']} corrosion | "
        f"{overall['n_background']} background-only"
    )
    print("\nMacro mean ± sample SD across held-out coatings (%), overlap metrics on corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        mean_value = overall[f"{metric}_macro_mean_across_coatings_pct"]
        sd_value = overall[f"{metric}_macro_sd_between_coatings_pp"]
        print(f"  {metric.capitalize():<10}: {mean_value:.2f} ± {sd_value:.2f}%")
    print("\nImage-wise mean (%), overlap metrics on corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        value = overall[f"{metric}_imagewise_mean_corroded_pct"]
        print(f"  {metric.capitalize():<10}: {value:.2f}%")
    print("\nCoverage metrics (all test images, including background-only):")
    print(
        f"  MAE image-wise mean: {overall['coverage_mae_imagewise_mean_all_images_pp']:.4f} pp"
    )
    print(
        f"  MAE macro mean across coatings: "
        f"{overall['coverage_mae_macro_mean_across_coatings_pp']:.4f} pp"
    )
    print(
        f"  Bias image-wise mean: {overall['coverage_bias_imagewise_mean_all_images_pp']:+.4f} pp"
    )
    print(
        f"  Bias macro mean across coatings: "
        f"{overall['coverage_bias_macro_mean_across_coatings_pp']:+.4f} pp"
    )
    print("\nSaved outputs:")
    print(f"  Per-coating folders: {output_root}")
    print(f"  Summary CSV: {summary_path}")
    print(f"  All per-image CSV: {per_image_path}")
    print(f"  Overall summary JSON: {overall_path}")


if __name__ == "__main__":
    main()
