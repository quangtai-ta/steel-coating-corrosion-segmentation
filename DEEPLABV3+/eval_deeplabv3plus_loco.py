"""Evaluate DeepLabV3+ on the four held-out coating systems in LOCO.

Foreground overlap metrics (Dice/IoU/precision/recall) are averaged over
corrosion-containing images only. Coverage MAE and signed coverage bias are
computed over every evaluated image, including background-only images.
Per-image diagnostic fields are retained in CSV for traceability; background
false-positive aggregates are not added to the main summary JSON/console.
"""

from __future__ import annotations

import argparse
import json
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


def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        has_configs = (candidate / "configs.py").is_file() or (candidate / "configs").is_dir()
        if (candidate / "shared_utils").is_dir() and has_configs:
            return candidate
    raise RuntimeError(
        "Could not locate the project root. Place this evaluator in the project "
        "scripts directory (or a subdirectory) containing shared_utils and configs.py/configs/."
    )


BASE_DIR = find_project_root()
sys.path.insert(0, str(BASE_DIR))

from configs import METADATA_PATH, SAVE_DIR, DEVICE, MODEL_CONFIGS  # noqa: E402
from shared_utils.augmentation import get_val_transform  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402


COATINGS = ("1F", "2U", "3S", "4C")
DATASET_DIR = BASE_DIR / "dataset"
SPLIT_DIR = DATASET_DIR / "loco_splits"
EXPECTED_TOTAL_IMAGES = 526
EXPECTED_BACKGROUND_IMAGES = 20
EXPECTED_TEST_IMAGE_COUNTS = {"1F": 127, "2U": 131, "3S": 136, "4C": 132}
EXPECTED_BASE_COUNTS = {"train": 12, "val": 3, "test": 5}
EXPECTED_BACKGROUND_COUNTS = {"train": 12, "val": 3, "test": 5}
BACKGROUND_SUFFIX_TO_LEVEL = {
    "A": "0.03",
    "B": "0.1",
    "C": "0.3",
    "D": "1",
    "E": "3",
}


def safe_torch_load(path: Path, device: torch.device) -> Any:
    """Load a checkpoint across PyTorch versions with explicit map_location."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def get_base_id(specimen_id: str) -> str:
    parts = str(specimen_id).strip().split("-")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse specimen_id: {specimen_id!r}")

    coating, defect_level = parts[0], parts[1]
    if defect_level == "0":
        if len(parts) < 4:
            raise ValueError(f"Background ID has no mapping suffix: {specimen_id!r}")
        suffix = parts[3]
        if suffix not in BACKGROUND_SUFFIX_TO_LEVEL:
            raise ValueError(
                f"Unknown background suffix {suffix!r} in {specimen_id!r}"
            )
        defect_level = BACKGROUND_SUFFIX_TO_LEVEL[suffix]
    return f"{coating}-{defect_level}"


def _basename(path_value: Any) -> str:
    return str(path_value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def _resolve_dataset_path(path_value: Any) -> Path:
    path = Path(str(path_value).strip())
    return path if path.is_absolute() else DATASET_DIR / path


def load_and_validate_split(coating: str) -> dict[str, Any]:
    split_path = SPLIT_DIR / f"loco_{coating}.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"LOCO split JSON not found: {split_path}")

    with split_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, list) or len(payload) != 1:
        raise ValueError(
            f"{split_path.name}: expected a list containing exactly one fold."
        )

    fold = payload[0]
    id_sets: dict[str, set[str]] = {}
    base_sets: dict[str, set[str]] = {}
    all_ids: list[str] = []
    all_images: list[str] = []
    all_masks: list[str] = []

    for part in ("train", "val", "test"):
        if part not in fold:
            raise KeyError(f"{split_path.name}: missing '{part}' section.")
        section = fold[part]
        required = ("base_ids", "specimens", "images", "masks", "rust_percentages")
        missing = [key for key in required if key not in section]
        if missing:
            raise KeyError(f"{split_path.name}/{part}: missing keys {missing}.")

        arrays = {key: section[key] for key in required}
        if any(not isinstance(value, list) for value in arrays.values()):
            raise TypeError(f"{split_path.name}/{part}: expected list values.")

        # base_ids is a list of unique physical specimens (12/3/5 entries),
        # whereas the other four fields are aligned image-level arrays.
        aligned_keys = ("specimens", "images", "masks", "rust_percentages")
        lengths = {key: len(section[key]) for key in aligned_keys}
        if len(set(lengths.values())) != 1 or next(iter(lengths.values())) == 0:
            raise ValueError(
                f"{split_path.name}/{part}: image-level arrays must have the "
                f"same non-zero length: {lengths}."
            )
        if not section["base_ids"]:
            raise ValueError(f"{split_path.name}/{part}: base_ids must not be empty.")

        ids = [str(x).strip() for x in section["specimens"]]
        images = [str(x).strip() for x in section["images"]]
        masks = [str(x).strip() for x in section["masks"]]
        base_id_list = [str(x).strip() for x in section["base_ids"]]
        if len(base_id_list) != len(set(base_id_list)):
            raise ValueError(f"{split_path.name}/{part}: duplicate base_ids.")
        declared_bases = set(base_id_list)

        for name, values in (("specimens", ids), ("images", images), ("masks", masks)):
            if len(values) != len(set(values)):
                raise ValueError(f"{split_path.name}/{part}: duplicate {name}.")

        derived_bases = {get_base_id(x) for x in ids}
        if derived_bases != declared_bases:
            raise ValueError(f"{split_path.name}/{part}: base_ids do not match specimen IDs.")
        if len(declared_bases) != EXPECTED_BASE_COUNTS[part]:
            raise ValueError(
                f"{split_path.name}/{part}: expected {EXPECTED_BASE_COUNTS[part]} "
                f"base IDs, found {len(declared_bases)}."
            )

        background_count = sum(1 for x in ids if x.split("-")[1] == "0")
        if background_count != EXPECTED_BACKGROUND_COUNTS[part]:
            raise ValueError(
                f"{split_path.name}/{part}: expected "
                f"{EXPECTED_BACKGROUND_COUNTS[part]} background images, "
                f"found {background_count}."
            )

        id_sets[part] = set(ids)
        base_sets[part] = declared_bases
        all_ids.extend(ids)
        all_images.extend(images)
        all_masks.extend(masks)

    for left, right in (
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ):
        if id_sets[left] & id_sets[right]:
            raise ValueError(f"{split_path.name}: image IDs overlap between {left} and {right}.")
        if base_sets[left] & base_sets[right]:
            raise ValueError(f"{split_path.name}: base specimen leakage between {left} and {right}.")

    for part in ("train", "val"):
        if any(base.split("-", 1)[0] == coating for base in base_sets[part]):
            raise ValueError(f"{split_path.name}: held-out coating leaked into {part}.")
    if any(base.split("-", 1)[0] != coating for base in base_sets["test"]):
        raise ValueError(f"{split_path.name}: test contains a non-held-out coating.")

    if len(all_ids) != EXPECTED_TOTAL_IMAGES or len(set(all_ids)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: expected 526 unique image IDs.")
    if len(set(all_images)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: expected 526 unique image paths.")
    if len(set(all_masks)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: expected 526 unique mask paths.")
    if sum(1 for x in all_ids if x.split("-")[1] == "0") != EXPECTED_BACKGROUND_IMAGES:
        raise ValueError(f"{split_path.name}: expected exactly 20 background-only images.")

    return fold


def validate_all_splits() -> dict[str, dict[str, Any]]:
    folds = {coating: load_and_validate_split(coating) for coating in COATINGS}

    all_test_ids: set[str] = set()
    all_test_images: set[str] = set()
    for coating, fold in folds.items():
        ids = {str(x).strip() for x in fold["test"]["specimens"]}
        images = {str(x).strip() for x in fold["test"]["images"]}
        if all_test_ids & ids or all_test_images & images:
            raise ValueError(f"LOCO test sets overlap at held-out coating {coating}.")
        all_test_ids.update(ids)
        all_test_images.update(images)

    if len(all_test_ids) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(
            f"Four LOCO test sets should partition 526 images; found {len(all_test_ids)}."
        )
    if len(all_test_images) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(
            "Four LOCO test sets should contain 526 unique image paths; "
            f"found {len(all_test_images)}."
        )
    return folds


def validate_metadata_and_files(
    folds: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    metadata_path = Path(METADATA_PATH)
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
    all_ids: set[str] = set()
    all_paths: set[str] = set()

    for coating, fold in folds.items():
        for part in ("train", "val", "test"):
            section = fold[part]
            for specimen_id, image_path, mask_path in zip(
                section["specimens"], section["images"], section["masks"]
            ):
                specimen_id = str(specimen_id).strip()
                all_ids.add(specimen_id)
                if specimen_id not in metadata_by_id.index:
                    raise ValueError(f"{specimen_id} is absent from metadata.csv.")
                row = metadata_by_id.loc[specimen_id]
                if _basename(row["image_path"]) != _basename(image_path):
                    raise ValueError(f"Image path mismatch for {specimen_id}.")
                if _basename(row["mask_path"]) != _basename(mask_path):
                    raise ValueError(f"Mask path mismatch for {specimen_id}.")
                all_paths.update((str(image_path), str(mask_path)))

    if all_ids != set(metadata["specimen_id"]):
        raise ValueError("JSON specimen IDs do not match the 526 metadata IDs.")

    missing_files = []
    for value in sorted(all_paths):
        path = _resolve_dataset_path(value)
        if not path.is_file():
            missing_files.append(str(path))
            if len(missing_files) >= 10:
                break
    if missing_files:
        raise FileNotFoundError(
            "Some image/mask files referenced by LOCO JSONs were not found. "
            "First missing paths:\n" + "\n".join(missing_files)
        )

    return metadata


def prepare_masks(masks: torch.Tensor, device: torch.device) -> torch.Tensor:
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3:
        raise ValueError(f"Expected masks (B,H,W), received {tuple(masks.shape)}.")
    if masks.is_floating_point():
        masks = masks.round()
    masks = masks.to(device=device, dtype=torch.long, non_blocking=True)
    values = set(int(v) for v in torch.unique(masks).detach().cpu().tolist())
    if not values.issubset({0, 1}):
        raise ValueError(f"Expected binary GT mask values {{0,1}}, got {sorted(values)}.")
    return masks


def calculate_image_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, Any]:
    """Per-image foreground metrics and mask-derived coverage measurements."""
    if prediction.ndim != 2 or target.ndim != 2:
        raise ValueError(
            f"Expected 2D prediction/target, got {tuple(prediction.shape)} and {tuple(target.shape)}."
        )
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction/GT size mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}."
        )
    pred_mask = prediction == 1
    target_mask = target == 1

    pred_count = int(pred_mask.sum().item())
    target_count = int(target_mask.sum().item())
    intersection = int((pred_mask & target_mask).sum().item())
    false_positive = int((pred_mask & ~target_mask).sum().item())
    total_pixels = int(target.numel())
    if total_pixels <= 0:
        raise ValueError("Encountered an empty mask tensor with zero pixels.")

    gt_coverage = 100.0 * target_count / total_pixels
    pred_coverage = 100.0 * pred_count / total_pixels
    image_type = "corrosion" if target_count > 0 else "background_only"

    result = {
        "image_type": image_type,
        "gt_coverage_pct": gt_coverage,
        "pred_coverage_pct": pred_coverage,
        "coverage_error_pp": pred_coverage - gt_coverage,
        "absolute_coverage_error_pp": abs(pred_coverage - gt_coverage),
        "ground_truth_corrosion_pixels": target_count,
        "predicted_corrosion_pixels": pred_count,
        "false_positive_pixels": false_positive,
        "pixel_accuracy": float((prediction == target).float().mean().item()),
        "clean_image_false_positive": bool(target_count == 0 and pred_count > 0),
        "dice": np.nan,
        "iou": np.nan,
        "precision": np.nan,
        "recall": np.nan,
    }

    # Empty-GT images are deliberately reported separately, not assigned
    # foreground overlap metrics of zero.
    if target_count > 0:
        union = pred_count + target_count - intersection
        result["dice"] = 2.0 * intersection / (pred_count + target_count + 1e-7)
        result["iou"] = intersection / (union + 1e-7)
        result["precision"] = intersection / (pred_count + 1e-7)
        result["recall"] = intersection / (target_count + 1e-7)

    return result


def evaluate_coating(
    coating: str,
    fold_data: dict[str, Any],
    metadata: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"DEVICE is set to {device}, but CUDA is unavailable.")

    test_data = fold_data["test"]
    output_dir = Path(SAVE_DIR) / f"deeplabv3plus_loco_{coating}"
    checkpoint_path = output_dir / "best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. Train held-out {coating} first."
        )

    backbone = MODEL_CONFIGS["deeplabv3plus"].get("backbone", "mobilenet_v2")
    model = smp.DeepLabV3Plus(
        encoder_name=backbone,
        encoder_weights=None,
        in_channels=3,
        classes=2,
    )
    checkpoint = safe_torch_load(checkpoint_path, device)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise KeyError(f"Checkpoint must contain a 'model' state dict: {checkpoint_path}")

    if str(checkpoint.get("held_out_coating", "")) != coating:
        raise ValueError(
            f"Checkpoint held_out_coating mismatch for {coating}: "
            f"{checkpoint.get('held_out_coating')!r}"
        )
    checkpoint_epoch = checkpoint.get("epoch")
    if checkpoint_epoch is None or int(checkpoint_epoch) < 1:
        raise ValueError(
            f"Checkpoint must contain a valid one-based epoch; found {checkpoint_epoch!r}."
        )
    checkpoint_backbone = checkpoint.get("backbone")
    if checkpoint_backbone is not None and str(checkpoint_backbone) != str(backbone):
        raise ValueError(
            f"Checkpoint backbone {checkpoint_backbone!r} does not match "
            f"MODEL_CONFIGS backbone {backbone!r}."
        )
    state_dict = checkpoint["model"]
    if not isinstance(state_dict, dict) or not state_dict:
        raise TypeError("Checkpoint 'model' entry must be a non-empty state-dict mapping.")
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()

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

    metadata = metadata.copy()
    metadata["specimen_id"] = metadata["specimen_id"].astype(str).str.strip()
    metadata_by_id = metadata.set_index("specimen_id")

    rows: list[dict[str, Any]] = []
    sample_offset = 0
    with torch.inference_mode():
        for images, masks in tqdm(test_loader, desc=f"Eval DeepLabV3+ LOCO {coating}"):
            images = images.to(device, non_blocking=True)
            masks = prepare_masks(masks, device)
            logits = model(images)
            if logits.ndim != 4 or logits.shape[1] != 2:
                raise ValueError(
                    f"DeepLabV3+ expected logits with shape (B,2,H,W), got {tuple(logits.shape)}."
                )
            if logits.shape[-2:] != masks.shape[-2:]:
                logits = F.interpolate(
                    logits,
                    size=masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            predictions = torch.argmax(logits, dim=1)

            for sample_in_batch, (prediction, target) in enumerate(zip(predictions, masks)):
                sample_index = sample_offset + sample_in_batch
                if sample_index >= len(test_data["specimens"]):
                    raise RuntimeError(f"{coating}: DataLoader returned more images than the LOCO JSON.")

                specimen_id = str(test_data["specimens"][sample_index]).strip()
                metrics = calculate_image_metrics(prediction, target)
                instrument_rust_percentage = test_data["rust_percentages"][sample_index]
                if "rust_percentage" in metadata_by_id.columns:
                    metadata_rust_percentage = metadata_by_id.loc[specimen_id, "rust_percentage"]
                    if pd.notna(metadata_rust_percentage):
                        instrument_rust_percentage = metadata_rust_percentage

                rows.append(
                    {
                        "coating_held_out": coating,
                        "specimen_id": specimen_id,
                        "image_path": test_data["images"][sample_index],
                        "mask_path": test_data["masks"][sample_index],
                        # Kept only as a traceability field; not used for coverage metrics.
                        "metadata_rust_percentage": instrument_rust_percentage,
                        **metrics,
                    }
                )
            sample_offset += int(images.shape[0])

    if len(rows) != len(test_data["specimens"]):
        raise RuntimeError(
            f"{coating}: evaluated {len(rows)} images, but JSON test contains "
            f"{len(test_data['specimens'])}."
        )

    per_image = pd.DataFrame(rows)
    corrosion_rows = per_image[per_image["image_type"] == "corrosion"]
    background_rows = per_image[per_image["image_type"] == "background_only"]
    observed_counts = {
        "total": int(len(per_image)),
        "corrosion": int(len(corrosion_rows)),
        "background_only": int(len(background_rows)),
    }
    expected_counts = {
        "total": EXPECTED_TEST_IMAGE_COUNTS[coating],
        "corrosion": EXPECTED_TEST_IMAGE_COUNTS[coating] - EXPECTED_BACKGROUND_COUNTS["test"],
        "background_only": EXPECTED_BACKGROUND_COUNTS["test"],
    }
    if observed_counts != expected_counts:
        raise RuntimeError(
            f"{coating}: expected test image counts {expected_counts}, observed {observed_counts}."
        )
    if corrosion_rows.empty:
        raise RuntimeError(f"{coating}: no corrosion-containing test images.")

    def finite_checkpoint_value(key: str) -> float | None:
        value = checkpoint.get(key)
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if np.isfinite(number) else None

    summary = {
        "coating": coating,
        "checkpoint_epoch": int(checkpoint["epoch"]) if checkpoint.get("epoch") is not None else None,
        "best_val_loss": finite_checkpoint_value("best_val_loss"),
        "best_val_dice": finite_checkpoint_value("best_val_dice"),
        "n_total": observed_counts["total"],
        "n_corroded": observed_counts["corrosion"],
        "n_background": observed_counts["background_only"],
        "dice_corroded_image_mean_pct": float(corrosion_rows["dice"].mean() * 100.0),
        "iou_corroded_image_mean_pct": float(corrosion_rows["iou"].mean() * 100.0),
        "precision_corroded_image_mean_pct": float(corrosion_rows["precision"].mean() * 100.0),
        "recall_corroded_image_mean_pct": float(corrosion_rows["recall"].mean() * 100.0),
        "coverage_mae_all_image_mean_pp": float(per_image["absolute_coverage_error_pp"].mean()),
        "coverage_bias_all_image_mean_pp": float(per_image["coverage_error_pp"].mean()),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(output_dir / "eval_per_image.csv", index=False)
    with (output_dir / "eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"\n--- DeepLabV3+ LOCO | held-out {coating} ---")
    print(
        f"Test images: {summary['n_total']} total | "
        f"{summary['n_corroded']} corrosion | {summary['n_background']} background-only"
    )
    for metric in ("dice", "iou", "precision", "recall"):
        print(
            f"{metric.capitalize():<10}: "
            f"{summary[f'{metric}_corroded_image_mean_pct']:.2f}% (corrosion images)"
        )
    print(f"Coverage MAE : {summary['coverage_mae_all_image_mean_pp']:.4f} pp (all images)")
    print(f"Coverage bias: {summary['coverage_bias_all_image_mean_pp']:+.4f} pp (all images)")
    print(f"Per-image CSV saved: {output_dir / 'eval_per_image.csv'}")

    return summary, per_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DeepLabV3+ LOCO checkpoints.")
    parser.add_argument(
        "--coatings",
        nargs="+",
        choices=COATINGS,
        default=list(COATINGS),
        help="Held-out coating(s). Defaults to all four.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.coatings) != len(set(args.coatings)):
        raise ValueError("The --coatings list contains duplicates.")

    folds = validate_all_splits()
    metadata = validate_metadata_and_files(folds)
    print(
        f"Preflight passed: metadata={len(metadata)} rows, "
        f"unique IDs={metadata['specimen_id'].nunique()}."
    )

    summaries: list[dict[str, Any]] = []
    per_image_frames: list[pd.DataFrame] = []
    for coating in args.coatings:
        summary, per_image = evaluate_coating(coating, folds[coating], metadata)
        summaries.append(summary)
        per_image_frames.append(per_image)

    if not per_image_frames:
        raise RuntimeError("No coating was selected for evaluation.")

    summary_df = pd.DataFrame(summaries)
    all_per_image = pd.concat(per_image_frames, ignore_index=True)
    if all_per_image["specimen_id"].duplicated().any():
        duplicates = all_per_image.loc[
            all_per_image["specimen_id"].duplicated(keep=False), "specimen_id"
        ].tolist()
        raise RuntimeError(f"Duplicate specimen IDs across evaluated LOCO test sets: {duplicates[:10]}")

    corrosion_rows = all_per_image[all_per_image["image_type"] == "corrosion"]
    background_rows = all_per_image[all_per_image["image_type"] == "background_only"]
    overall: dict[str, Any] = {
        "coatings_evaluated": list(args.coatings),
        "n_total": int(len(all_per_image)),
        "n_corroded": int(len(corrosion_rows)),
        "n_background": int(len(background_rows)),
    }

    for metric in ("dice", "iou", "precision", "recall"):
        overall[f"{metric}_imagewise_mean_corroded_pct"] = float(
            corrosion_rows[metric].mean() * 100.0
        )
        coating_key = f"{metric}_corroded_image_mean_pct"
        overall[f"{metric}_macro_mean_across_coatings_pct"] = float(summary_df[coating_key].mean())

    # Coverage metrics use every image in each held-out coating, including clean negatives.
    overall["coverage_mae_imagewise_mean_all_images_pp"] = float(
        all_per_image["absolute_coverage_error_pp"].mean()
    )
    overall["coverage_bias_imagewise_mean_all_images_pp"] = float(
        all_per_image["coverage_error_pp"].mean()
    )
    overall["coverage_mae_macro_mean_across_coatings_pp"] = float(
        summary_df["coverage_mae_all_image_mean_pp"].mean()
    )
    overall["coverage_bias_macro_mean_across_coatings_pp"] = float(
        summary_df["coverage_bias_all_image_mean_pp"].mean()
    )

    if set(args.coatings) == set(COATINGS):
        observed = {
            "total": overall["n_total"],
            "corrosion": overall["n_corroded"],
            "background_only": overall["n_background"],
        }
        expected = {
            "total": EXPECTED_TOTAL_IMAGES,
            "corrosion": EXPECTED_TOTAL_IMAGES - EXPECTED_BACKGROUND_IMAGES,
            "background_only": EXPECTED_BACKGROUND_IMAGES,
        }
        if observed != expected:
            raise RuntimeError(f"All-coating LOCO expected counts {expected}, observed {observed}.")
        if len(args.coatings) != len(COATINGS):
            raise RuntimeError("All four LOCO coatings must be evaluated exactly once.")

    output_root = Path(SAVE_DIR)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_csv = output_root / "deeplabv3plus_loco_summary.csv"
    per_image_csv = output_root / "deeplabv3plus_loco_all_per_image.csv"
    summary_json = output_root / "deeplabv3plus_loco_summary.json"

    summary_df.to_csv(summary_csv, index=False)
    all_per_image.to_csv(per_image_csv, index=False)
    report = {"per_coating": summaries, "overall": overall}
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)

    print("\n" + "=" * 72)
    print("DeepLabV3+ LOCO SUMMARY")
    print("=" * 72)
    print(
        f"Evaluated images: {overall['n_total']} total | "
        f"{overall['n_corroded']} corrosion | {overall['n_background']} background-only"
    )
    print("\nImage-wise mean (%), overlap metrics on corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        print(f"  {metric.capitalize():<10}: {overall[f'{metric}_imagewise_mean_corroded_pct']:.2f}%")
    print("\nMacro mean across coatings (%), overlap metrics on corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        print(f"  {metric.capitalize():<10}: {overall[f'{metric}_macro_mean_across_coatings_pct']:.2f}%")
    print("\nCoverage metrics (all evaluated images, including background-only):")
    print(
        f"  MAE image-wise mean: {overall['coverage_mae_imagewise_mean_all_images_pp']:.4f} pp"
    )
    print(
        f"  MAE macro mean across coatings: {overall['coverage_mae_macro_mean_across_coatings_pp']:.4f} pp"
    )
    print(
        f"  Bias image-wise mean: {overall['coverage_bias_imagewise_mean_all_images_pp']:+.4f} pp"
    )
    print(
        f"  Bias macro mean across coatings: {overall['coverage_bias_macro_mean_across_coatings_pp']:+.4f} pp"
    )
    print(f"\nSummary CSV: {summary_csv}")
    print(f"Per-image CSV: {per_image_csv}")
    print(f"Summary JSON: {summary_json}")


if __name__ == "__main__":
    main()
