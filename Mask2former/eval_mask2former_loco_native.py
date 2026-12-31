"""Evaluate native Mask2Former (Swin-Tiny) on the four Paper 1 LOCO test sets.

Metric populations:
- Dice/IoU/Precision/Recall: 506 corrosion-containing images only.
- Coverage MAE and signed coverage bias: all 526 images, including 20 clean controls.
- Summary reports coating-level means, equal-weight macro means across coatings,
  and image-wise means across images. No separate background-diagnostic table is
  emitted; per-image negative-control fields remain available in CSV.

Expected checkpoints from train_mask2former_loco_native_ddp_verified.py:
    <SAVE_DIR>/mask2former_loco_native/mask2former_loco_<COATING>/best.pth
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import Mask2FormerForUniversalSegmentation


def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        has_config = (candidate / "configs.py").is_file() or (candidate / "configs").is_dir()
        if (candidate / "shared_utils").is_dir() and has_config:
            return candidate
    raise FileNotFoundError(
        "Could not locate project root containing shared_utils/ and configs.py or configs/."
    )


BASE_DIR = find_project_root()
sys.path.insert(0, str(BASE_DIR))

from configs import DEVICE, METADATA_PATH, MODEL_CONFIGS, SAVE_DIR  # noqa: E402
from shared_utils.augmentation import get_val_transform  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402
from mask2former_native_utils import (  # noqa: E402
    TRAINING_OBJECTIVE,
    mask2former_semantic_scores,
    prepare_binary_masks,
    require_native_checkpoint,
)

COATINGS = ("1F", "2U", "3S", "4C")
EXPECTED_TOTAL_IMAGES = 526
EXPECTED_CORROSION_IMAGES = 506
EXPECTED_BACKGROUND_IMAGES = 20
EXPECTED_IMAGE_COUNTS = {
    "1F": {"train": 320, "val": 79, "test": 127},
    "2U": {"train": 334, "val": 61, "test": 131},
    "3S": {"train": 311, "val": 79, "test": 136},
    "4C": {"train": 332, "val": 62, "test": 132},
}
EXPECTED_BASE_COUNTS = {"train": 12, "val": 3, "test": 5}
EXPECTED_BACKGROUND_COUNTS = {"train": 12, "val": 3, "test": 5}
BACKGROUND_SUFFIX_TO_LEVEL = {"A": "0.03", "B": "0.1", "C": "0.3", "D": "1", "E": "3"}


def resolve_project_path(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (BASE_DIR / path).resolve()


METADATA_FILE = resolve_project_path(METADATA_PATH)
DATASET_DIR = BASE_DIR / "dataset"
SPLIT_DIR = DATASET_DIR / "loco_splits"
DEFAULT_CHECKPOINT_DIR = resolve_project_path(SAVE_DIR) / "mask2former_loco_native"


def safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def basename(value: Any) -> str:
    return str(value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def resolve_dataset_file(value: Any) -> Path:
    """Resolve image/mask paths exactly as shared_utils.dataset.CorrosionDataset does."""
    path = Path(str(value).strip()).expanduser()
    if path.is_absolute():
        return path
    return (DATASET_DIR / path).resolve()


def get_base_id(specimen_id: str) -> str:
    parts = str(specimen_id).strip().split("-")
    if len(parts) < 3:
        raise ValueError(f"Cannot parse image-level specimen_id: {specimen_id!r}")
    coating, defect_level = parts[0], parts[1]
    if defect_level == "0":
        if len(parts) < 4 or parts[3] not in BACKGROUND_SUFFIX_TO_LEVEL:
            raise ValueError(f"Cannot map background specimen ID: {specimen_id!r}")
        defect_level = BACKGROUND_SUFFIX_TO_LEVEL[parts[3]]
    return f"{coating}-{defect_level}"


def load_metadata() -> pd.DataFrame:
    if not METADATA_FILE.is_file():
        raise FileNotFoundError(f"metadata.csv not found: {METADATA_FILE}")
    metadata = pd.read_csv(METADATA_FILE)
    required = {"specimen_id", "image_path", "mask_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing columns: {sorted(missing)}")
    if len(metadata) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"Expected 526 metadata rows, found {len(metadata)}.")
    if metadata["image_path"].map(basename).duplicated().any():
        raise ValueError("metadata.csv contains duplicate image filenames.")
    if metadata["mask_path"].map(basename).duplicated().any():
        raise ValueError("metadata.csv contains duplicate mask filenames.")
    if metadata[list(required)].isna().any().any():
        raise ValueError("metadata.csv has missing specimen_id/image_path/mask_path values.")
    metadata = metadata.copy()
    for column in required:
        metadata[column] = metadata[column].astype(str).str.strip()
    if metadata["specimen_id"].duplicated().any():
        raise ValueError("metadata.csv contains duplicate specimen_id values.")
    bases = {get_base_id(value) for value in metadata["specimen_id"]}
    if len(bases) != 20:
        raise ValueError(f"Expected 20 physical base specimens in metadata, found {len(bases)}.")
    clean = sum(str(value).split("-")[1] == "0" for value in metadata["specimen_id"])
    if clean != EXPECTED_BACKGROUND_IMAGES:
        raise ValueError(f"Expected 20 background-only image IDs, found {clean}.")
    return metadata


def load_and_validate_split(coating: str) -> dict[str, Any]:
    split_path = SPLIT_DIR / f"loco_{coating}.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"LOCO split JSON not found: {split_path}")
    with split_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        raise ValueError(f"{split_path.name}: expected a one-fold JSON list.")
    fold = payload[0]

    all_ids: list[str] = []
    all_images: list[str] = []
    all_masks: list[str] = []
    base_sets: dict[str, set[str]] = {}
    image_counts: dict[str, int] = {}
    for part in ("train", "val", "test"):
        section = fold.get(part)
        if not isinstance(section, dict):
            raise ValueError(f"{split_path.name}: missing {part} section.")
        required = ("base_ids", "specimens", "images", "masks", "rust_percentages")
        missing = [key for key in required if key not in section]
        if missing:
            raise ValueError(f"{split_path.name}/{part}: missing fields {missing}.")
        if any(not isinstance(section[key], list) for key in required):
            raise TypeError(f"{split_path.name}/{part}: expected list values for {required}.")
        ids = [str(x).strip() for x in section["specimens"]]
        images = [str(x).strip() for x in section["images"]]
        masks = [str(x).strip() for x in section["masks"]]
        base_ids = [str(x).strip() for x in section["base_ids"]]
        lengths = {len(ids), len(images), len(masks), len(section["rust_percentages"])}
        if len(lengths) != 1 or not ids:
            raise ValueError(f"{split_path.name}/{part}: image-level arrays are not aligned.")
        if len(set(base_ids)) != len(base_ids) or len(base_ids) != EXPECTED_BASE_COUNTS[part]:
            raise ValueError(
                f"{split_path.name}/{part}: expected {EXPECTED_BASE_COUNTS[part]} unique base IDs."
            )
        if any(len(set(values)) != len(values) for values in (ids, images, masks)):
            raise ValueError(f"{split_path.name}/{part}: duplicate IDs/image paths/mask paths.")
        derived_bases = {get_base_id(value) for value in ids}
        if derived_bases != set(base_ids):
            raise ValueError(f"{split_path.name}/{part}: base_ids do not match specimen IDs.")
        clean_count = sum(str(value).split("-")[1] == "0" for value in ids)
        if clean_count != EXPECTED_BACKGROUND_COUNTS[part]:
            raise ValueError(
                f"{split_path.name}/{part}: expected {EXPECTED_BACKGROUND_COUNTS[part]} "
                f"background-only images, found {clean_count}."
            )
        base_sets[part] = derived_bases
        image_counts[part] = len(ids)
        all_ids.extend(ids)
        all_images.extend(images)
        all_masks.extend(masks)

    if image_counts != EXPECTED_IMAGE_COUNTS[coating]:
        raise ValueError(
            f"{split_path.name}: expected image counts {EXPECTED_IMAGE_COUNTS[coating]}, "
            f"found {image_counts}."
        )
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if base_sets[left] & base_sets[right]:
            raise ValueError(f"{split_path.name}: physical specimen leakage {left}/{right}.")
    for part in ("train", "val"):
        if any(base.split("-", 1)[0] == coating for base in base_sets[part]):
            raise ValueError(f"{split_path.name}: held-out coating {coating} leaked into {part}.")
    if any(base.split("-", 1)[0] != coating for base in base_sets["test"]):
        raise ValueError(f"{split_path.name}: test contains a non-held-out coating specimen.")
    if len(all_ids) != EXPECTED_TOTAL_IMAGES or len(set(all_ids)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: expected a 526-image partition across all sections.")
    if len(set(all_images)) != EXPECTED_TOTAL_IMAGES or len(set(all_masks)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"{split_path.name}: image/mask paths are not unique across sections.")
    clean_total = sum(str(value).split("-")[1] == "0" for value in all_ids)
    if clean_total != EXPECTED_BACKGROUND_IMAGES:
        raise ValueError(f"{split_path.name}: expected 20 background-only IDs, found {clean_total}.")
    return {"fold": fold, "image_counts": image_counts, "base_counts": {k: len(v) for k, v in base_sets.items()}}


def validate_all_splits() -> dict[str, dict[str, Any]]:
    validated = {coating: load_and_validate_split(coating) for coating in COATINGS}
    test_ids: list[str] = []
    test_images: list[str] = []
    for coating, item in validated.items():
        test = item["fold"]["test"]
        ids = [str(x).strip() for x in test["specimens"]]
        images = [str(x).strip() for x in test["images"]]
        if set(x.split("-", 1)[0] for x in ids) != {coating}:
            raise ValueError(f"{coating}: LOCO test IDs do not belong exclusively to held-out coating.")
        test_ids.extend(ids)
        test_images.extend(images)
    if len(test_ids) != EXPECTED_TOTAL_IMAGES or len(set(test_ids)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError("Four LOCO test sets must partition 526 unique image IDs exactly once.")
    if len(set(test_images)) != EXPECTED_TOTAL_IMAGES:
        raise ValueError("Four LOCO test sets must partition 526 unique image paths exactly once.")
    return validated


def validate_metadata_and_files(
    validated: dict[str, dict[str, Any]], metadata: pd.DataFrame
) -> None:
    by_id = metadata.set_index("specimen_id", drop=False)
    all_ids: set[str] = set()
    for coating, item in validated.items():
        fold = item["fold"]
        for part in ("train", "val", "test"):
            section = fold[part]
            for specimen_id, image_path, mask_path in zip(
                section["specimens"], section["images"], section["masks"]
            ):
                specimen_id = str(specimen_id).strip()
                all_ids.add(specimen_id)
                if specimen_id not in by_id.index:
                    raise ValueError(f"{coating}/{part}: {specimen_id} missing from metadata.csv.")
                row = by_id.loc[specimen_id]
                if basename(image_path) != basename(row["image_path"]):
                    raise ValueError(f"{coating}/{part}: image filename mismatch for {specimen_id}.")
                if basename(mask_path) != basename(row["mask_path"]):
                    raise ValueError(f"{coating}/{part}: mask filename mismatch for {specimen_id}.")
                for label, value in (("image", image_path), ("mask", mask_path)):
                    resolved = resolve_dataset_file(value)
                    if not resolved.is_file():
                        raise FileNotFoundError(f"Missing {label} for {specimen_id}: {resolved}")
    if all_ids != set(metadata["specimen_id"]):
        raise ValueError("LOCO split IDs do not exactly match metadata.csv IDs.")


def calculate_image_metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, Any]:
    if prediction.ndim != 2 or target.ndim != 2 or prediction.shape != target.shape:
        raise ValueError(
            f"Expected equal 2D maps, got prediction={tuple(prediction.shape)}, "
            f"target={tuple(target.shape)}."
        )
    pred = prediction == 1
    gt = target == 1
    tp = int((pred & gt).sum().item())
    fp = int((pred & ~gt).sum().item())
    fn = int((~pred & gt).sum().item())
    tn = int((~pred & ~gt).sum().item())
    n_pixels = int(target.numel())
    if n_pixels <= 0:
        raise ValueError("Encountered a mask with zero pixels.")
    gt_coverage = 100.0 * (tp + fn) / n_pixels
    pred_coverage = 100.0 * (tp + fp) / n_pixels
    coverage_error = pred_coverage - gt_coverage
    has_corrosion = (tp + fn) > 0
    eps = 1e-7
    if has_corrosion:
        dice = 2.0 * tp / (2.0 * tp + fp + fn + eps)
        iou = tp / (tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
    else:
        dice = iou = precision = recall = np.nan
    return {
        "image_type": "corrosion" if has_corrosion else "background_only",
        "dice": float(dice), "iou": float(iou), "precision": float(precision), "recall": float(recall),
        "pixel_accuracy": float((tp + tn) / n_pixels),
        "gt_coverage_pct": float(gt_coverage), "pred_coverage_pct": float(pred_coverage),
        "coverage_error_pp": float(coverage_error),
        "absolute_coverage_error_pp": float(abs(coverage_error)),
        "ground_truth_corrosion_pixels": tp + fn, "predicted_corrosion_pixels": tp + fp,
        "intersection_pixels": tp, "false_positive_pixels": fp, "false_negative_pixels": fn,
        "true_negative_pixels": tn,
        "clean_image_false_positive": bool((not has_corrosion) and (tp + fp) > 0),
    }


def load_native_model(checkpoint_path: Path, coating: str, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = safe_torch_load(checkpoint_path)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise KeyError(f"Checkpoint has no model state_dict: {checkpoint_path}")
    require_native_checkpoint(checkpoint, checkpoint_path)
    if str(checkpoint.get("held_out_coating", "")) != coating:
        raise ValueError(
            f"Checkpoint coating mismatch: expected {coating}, "
            f"found {checkpoint.get('held_out_coating')!r}."
        )
    model_name = str(MODEL_CONFIGS["mask2former"].get(
        "model_name", "facebook/mask2former-swin-tiny-coco-panoptic"
    ))
    checkpoint_model_name = checkpoint.get("model_name")
    if not checkpoint_model_name:
        raise KeyError(f"{coating}: checkpoint is missing required model_name metadata.")
    if str(checkpoint_model_name) != model_name:
        raise ValueError(
            f"{coating}: model_name mismatch. Config={model_name!r}, "
            f"checkpoint={checkpoint_model_name!r}."
        )
    for required_key in ("best_val_loss", "best_val_dice"):
        if required_key not in checkpoint:
            raise KeyError(f"{coating}: checkpoint is missing {required_key!r}.")
        if not np.isfinite(float(checkpoint[required_key])):
            raise ValueError(f"{coating}: checkpoint {required_key} is not finite.")
    epoch = checkpoint.get("epoch")
    if epoch is None or int(epoch) < 1:
        raise ValueError(f"{coating}: invalid checkpoint epoch {epoch!r}.")
    local_files_only = bool(MODEL_CONFIGS["mask2former"].get("local_files_only", True))
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        model_name, num_labels=2, ignore_mismatched_sizes=True,
        local_files_only=local_files_only,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {int(epoch)}")  # Trainer records a one-based epoch.
    print(f"Checkpoint best_val_loss: {float(checkpoint.get('best_val_loss', np.nan)):.6f}")
    print(f"Checkpoint best_val_dice: {float(checkpoint.get('best_val_dice', np.nan)) * 100.0:.2f}%")
    return model, checkpoint


def evaluate_one_coating(
    coating: str,
    fold_data: dict[str, Any],
    metadata: pd.DataFrame,
    checkpoint_dir: Path,
    device: torch.device,
) -> tuple[dict[str, Any], pd.DataFrame]:
    checkpoint_path = checkpoint_dir / f"mask2former_loco_{coating}" / "best.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Mask2Former LOCO checkpoint not found: {checkpoint_path}")
    test = fold_data["test"]
    ids = [str(x).strip() for x in test["specimens"]]
    metadata_index = metadata.set_index("specimen_id", drop=False)
    test_meta = metadata_index.loc[ids].reset_index(drop=True)
    for index, row in test_meta.iterrows():
        if basename(row["image_path"]) != basename(test["images"][index]):
            raise ValueError(f"{coating}: test image order/path mismatch at row {index}.")
        if basename(row["mask_path"]) != basename(test["masks"][index]):
            raise ValueError(f"{coating}: test mask order/path mismatch at row {index}.")

    # Use the exact test image/mask order stored in the LOCO JSON, which is
    # also the authoritative order audited by the trainer.
    dataset = CorrosionDataset(
        [str(x).strip() for x in test["images"]],
        [str(x).strip() for x in test["masks"]],
        transform=get_val_transform(),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                        pin_memory=(device.type == "cuda"))
    model, checkpoint = load_native_model(checkpoint_path, coating, device)

    rows: list[dict[str, Any]] = []
    sample_index = 0
    with torch.inference_mode():
        for images, masks in tqdm(loader, desc=f"Mask2Former LOCO {coating}"):
            images = images.to(device, non_blocking=True)
            masks = prepare_binary_masks(masks.to(device, non_blocking=True))
            outputs = model(pixel_values=images)
            scores = mask2former_semantic_scores(outputs, target_size=tuple(masks.shape[-2:]))
            predictions = scores.argmax(dim=1)
            for prediction, target in zip(predictions, masks):
                if sample_index >= len(ids):
                    raise RuntimeError(f"{coating}: evaluator returned extra images.")
                image_id = ids[sample_index]
                ref_value = test["rust_percentages"][sample_index]
                metrics = calculate_image_metrics(prediction, target)
                rows.append({
                    "coating_held_out": coating,
                    "specimen_id": image_id,
                    "image_path": str(test["images"][sample_index]),
                    "mask_path": str(test["masks"][sample_index]),
                    # Kept for traceability; it is not used in mask-derived coverage metrics.
                    "rust_percentage_reference": ref_value,
                    **metrics,
                })
                sample_index += 1
    if sample_index != len(ids):
        raise RuntimeError(f"{coating}: evaluated {sample_index} images, expected {len(ids)}.")

    per_image = pd.DataFrame(rows)
    corrosion = per_image[per_image["image_type"] == "corrosion"]
    background = per_image[per_image["image_type"] == "background_only"]
    if len(background) != 5 or len(corrosion) + len(background) != EXPECTED_IMAGE_COUNTS[coating]["test"]:
        raise RuntimeError(
            f"{coating}: incorrect evaluated population: corrosion={len(corrosion)}, "
            f"background={len(background)}."
        )

    summary = {
        "coating": coating,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_best_val_loss": float(checkpoint.get("best_val_loss", np.nan)),
        "checkpoint_best_val_dice_corrosion_only": float(checkpoint.get("best_val_dice", np.nan)),
        "n_total": int(len(per_image)),
        "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
        "dice_corroded_image_mean_pct": float(corrosion["dice"].mean() * 100.0),
        "iou_corroded_image_mean_pct": float(corrosion["iou"].mean() * 100.0),
        "precision_corroded_image_mean_pct": float(corrosion["precision"].mean() * 100.0),
        "recall_corroded_image_mean_pct": float(corrosion["recall"].mean() * 100.0),
        "coverage_mae_all_image_mean_pp": float(per_image["absolute_coverage_error_pp"].mean()),
        "coverage_bias_all_image_mean_pp": float(per_image["coverage_error_pp"].mean()),
    }
    return summary, per_image


def mean_sample_sd(values: list[float]) -> tuple[float | None, float | None]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None, None
    return float(array.mean()), float(array.std(ddof=1)) if array.size > 1 else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate native Mask2Former LOCO checkpoints.")
    parser.add_argument("--coatings", nargs="+", choices=COATINGS, default=list(COATINGS))
    parser.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.coatings) != len(set(args.coatings)):
        raise ValueError("Duplicate coating names were supplied.")
    checkpoint_dir = Path(args.checkpoint_dir).expanduser()
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = (BASE_DIR / checkpoint_dir).resolve()
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else checkpoint_dir / "evaluation"
    if not output_dir.is_absolute():
        output_dir = (BASE_DIR / output_dir).resolve()

    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"configs.DEVICE={DEVICE!r}, but CUDA is unavailable.")

    metadata = load_metadata()
    splits = validate_all_splits()
    validate_metadata_and_files(splits, metadata)
    print(
        f"LOCO preflight passed: metadata={len(metadata)} rows, "
        "four held-out test sets partition all 526 images; all files exist."
    )

    checkpoint_paths = {
        coating: checkpoint_dir / f"mask2former_loco_{coating}" / "best.pth"
        for coating in args.coatings
    }
    missing = [str(path) for path in checkpoint_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Mask2Former LOCO checkpoint(s):\n" + "\n".join(missing))

    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    frames: list[pd.DataFrame] = []
    for coating in args.coatings:
        summary, per_image = evaluate_one_coating(
            coating, splits[coating]["fold"], metadata, checkpoint_dir, device
        )
        summaries.append(summary)
        frames.append(per_image)
        coating_dir = output_dir / coating
        coating_dir.mkdir(parents=True, exist_ok=True)
        per_image.to_csv(coating_dir / "eval_per_image.csv", index=False)
        with (coating_dir / "eval_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False, allow_nan=False)
        print(f"\n--- Mask2Former LOCO | held-out {coating} ---")
        print(f"Images: {summary['n_total']} total | {summary['n_corroded']} corrosion | {summary['n_background']} background-only")
        for metric in ("dice", "iou", "precision", "recall"):
            print(f"{metric.capitalize():<12}: {summary[f'{metric}_corroded_image_mean_pct']:.2f}%")
        print(f"Coverage MAE : {summary['coverage_mae_all_image_mean_pp']:.4f} pp (all images)")
        print(f"Coverage bias: {summary['coverage_bias_all_image_mean_pp']:+.4f} pp (all images)")

    all_per_image = pd.concat(frames, ignore_index=True)
    if all_per_image["specimen_id"].duplicated().any():
        raise RuntimeError("Duplicate image IDs detected across evaluated LOCO coatings.")
    corrosion = all_per_image[all_per_image["image_type"] == "corrosion"]
    background = all_per_image[all_per_image["image_type"] == "background_only"]

    overall: dict[str, Any] = {
        "training_objective": TRAINING_OBJECTIVE,
        "coatings_evaluated": list(args.coatings),
        "n_total": int(len(all_per_image)),
        "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
    }
    for metric in ("dice", "iou", "precision", "recall"):
        column = f"{metric}_corroded_image_mean_pct"
        macro_mean, macro_sd = mean_sample_sd([row[column] for row in summaries])
        overall[f"{metric}_macro_mean_across_coatings_pct"] = macro_mean
        overall[f"{metric}_sd_between_coatings_pp"] = macro_sd
        overall[f"{metric}_imagewise_mean_corroded_pct"] = float(corrosion[metric].mean() * 100.0)
    for metric, field, column in (
        ("coverage_mae", "coverage_mae_all_image_mean_pp", "absolute_coverage_error_pp"),
        ("coverage_bias", "coverage_bias_all_image_mean_pp", "coverage_error_pp"),
    ):
        macro_mean, macro_sd = mean_sample_sd([row[field] for row in summaries])
        overall[f"{metric}_macro_mean_across_coatings_pp"] = macro_mean
        overall[f"{metric}_sd_between_coatings_pp"] = macro_sd
        overall[f"{metric}_imagewise_mean_all_images_pp"] = float(all_per_image[column].mean())

    if set(args.coatings) == set(COATINGS):
        observed = {"total": len(all_per_image), "corrosion": len(corrosion), "background_only": len(background)}
        expected = {"total": EXPECTED_TOTAL_IMAGES, "corrosion": EXPECTED_CORROSION_IMAGES,
                    "background_only": EXPECTED_BACKGROUND_IMAGES}
        if observed != expected:
            raise RuntimeError(f"All-four-coating LOCO expected {expected}; observed {observed}.")

    summary_csv = output_dir / "mask2former_loco_summary.csv"
    per_image_csv = output_dir / "mask2former_loco_all_per_image.csv"
    summary_json = output_dir / "mask2former_loco_summary.json"
    pd.DataFrame(summaries).to_csv(summary_csv, index=False)
    all_per_image.to_csv(per_image_csv, index=False)
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump({"per_coating": summaries, "overall": overall}, handle, indent=2,
                  ensure_ascii=False, allow_nan=False)

    print("\n" + "=" * 74)
    print("Mask2Former native LOCO SUMMARY")
    print("=" * 74)
    print(f"Images: {overall['n_total']} total | {overall['n_corroded']} corrosion | {overall['n_background']} background-only")
    print("Image-wise mean (%), overlap metrics on corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        print(f"  {metric.capitalize():<10}: {overall[f'{metric}_imagewise_mean_corroded_pct']:.2f}%")
    print("Macro mean across coatings (%), overlap metrics on corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        print(f"  {metric.capitalize():<10}: {overall[f'{metric}_macro_mean_across_coatings_pct']:.2f}%")
    print("Coverage metrics on all evaluated images (including background-only):")
    print(f"  MAE image-wise mean: {overall['coverage_mae_imagewise_mean_all_images_pp']:.4f} pp")
    print(f"  MAE macro mean across coatings: {overall['coverage_mae_macro_mean_across_coatings_pp']:.4f} pp")
    print(f"  Bias image-wise mean: {overall['coverage_bias_imagewise_mean_all_images_pp']:+.4f} pp")
    print(f"  Bias macro mean across coatings: {overall['coverage_bias_macro_mean_across_coatings_pp']:+.4f} pp")
    print("Saved outputs:")
    print(f"  Summary CSV: {summary_csv}")
    print(f"  Per-image CSV: {per_image_csv}")
    print(f"  Summary JSON: {summary_json}")


if __name__ == "__main__":
    main()
