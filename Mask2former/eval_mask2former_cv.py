"""Evaluate native Mask2Former checkpoints on the five grouped-CV test folds.

Paper 1 evaluation conventions:
- Dice/IoU/Precision/Recall: image-wise means over corrosion-containing images only.
- Coverage MAE and signed coverage bias: all evaluated images, including clean controls.
- CV summary: macro-fold mean +/- sample SD and image-wise mean.
- Semantic inference follows the native Mask2Former query formulation in
  mask2former_native_utils.mask2former_semantic_scores().

Expected checkpoints (written by train_mask2former_native_ddp.py):
    <SAVE_DIR>/mask2former_native/fold1_best.pth ... fold5_best.pth
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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

from configs import CV_SPLITS_PATH, DEVICE, METADATA_PATH, MODEL_CONFIGS, SAVE_DIR  # noqa: E402
from shared_utils.augmentation import get_val_transform  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402
from mask2former_native_utils import (  # noqa: E402
    TRAINING_OBJECTIVE,
    mask2former_semantic_scores,
    prepare_binary_masks,
    require_native_checkpoint,
)

N_FOLDS = 5
EXPECTED_FULL_COUNTS = {"total": 526, "corrosion": 506, "background_only": 20}
EXPECTED_FOLD_COUNTS = {
    1: {"total": 114, "corrosion": 110, "background_only": 4},
    2: {"total": 107, "corrosion": 103, "background_only": 4},
    3: {"total": 95, "corrosion": 91, "background_only": 4},
    4: {"total": 114, "corrosion": 110, "background_only": 4},
    5: {"total": 96, "corrosion": 92, "background_only": 4},
}


def resolve_config_path(value: Any, label: str) -> Path:
    path = Path(str(value)).expanduser()
    candidates = [path] if path.is_absolute() else [BASE_DIR / path, Path.cwd() / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Cannot find {label} {str(value)!r}. Checked: " + "; ".join(map(str, candidates))
    )


def resolve_save_dir(value: Any) -> Path:
    path = Path(str(value)).expanduser()
    return path.resolve() if path.is_absolute() else (BASE_DIR / path).resolve()


METADATA_FILE = resolve_config_path(METADATA_PATH, "metadata CSV")
CV_SPLITS_FILE = resolve_config_path(CV_SPLITS_PATH, "CV split JSON")
DEFAULT_CHECKPOINT_DIR = resolve_save_dir(SAVE_DIR) / "mask2former_native"


def safe_torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch versions before weights_only was introduced.
        return torch.load(path, map_location="cpu")


def basename(value: Any) -> str:
    return str(value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def resolve_dataset_file(value: Any) -> Path:
    """Resolve image/mask paths exactly as shared_utils.dataset.CorrosionDataset does."""
    path = Path(str(value).strip()).expanduser()
    if path.is_absolute():
        return path
    return (BASE_DIR / "dataset" / path).resolve()


def load_metadata() -> pd.DataFrame:
    metadata = pd.read_csv(METADATA_FILE)
    required = {"specimen_id", "image_path", "mask_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata.csv is missing columns: {sorted(missing)}")
    if len(metadata) != 526:
        raise ValueError(f"Expected 526 metadata rows, found {len(metadata)}.")
    if metadata[list(required)].isna().any().any():
        raise ValueError("metadata.csv contains missing specimen_id/image_path/mask_path values.")
    metadata = metadata.copy()
    for column in required:
        metadata[column] = metadata[column].astype(str).str.strip()
    if metadata["specimen_id"].duplicated().any():
        raise ValueError("metadata.csv contains duplicate specimen_id values.")
    return metadata


def load_and_validate_cv_splits(metadata: pd.DataFrame) -> list[dict[str, Any]]:
    with CV_SPLITS_FILE.open("r", encoding="utf-8") as handle:
        splits = json.load(handle)
    if not isinstance(splits, list) or len(splits) != N_FOLDS:
        raise ValueError(f"Expected exactly {N_FOLDS} CV folds in {CV_SPLITS_FILE}.")

    metadata_index = metadata.set_index("specimen_id", drop=False)
    all_test_ids: list[str] = []
    for index, fold in enumerate(splits, start=1):
        if not isinstance(fold, dict) or not isinstance(fold.get("test"), dict):
            raise ValueError(f"CV fold {index} has no valid test section.")
        test = fold["test"]
        ids = [str(x).strip() for x in test.get("specimens", [])]
        images = [str(x).strip() for x in test.get("images", [])]
        masks = [str(x).strip() for x in test.get("masks", [])]
        if not ids or not (len(ids) == len(images) == len(masks)):
            raise ValueError(
                f"CV fold {index}: test specimens/images/masks must be non-empty and aligned."
            )
        if len(set(ids)) != len(ids):
            raise ValueError(f"CV fold {index}: duplicate test specimen IDs.")
        if len(set(map(basename, images))) != len(images):
            raise ValueError(f"CV fold {index}: duplicate test image paths.")
        if len(set(map(basename, masks))) != len(masks):
            raise ValueError(f"CV fold {index}: duplicate test mask paths.")

        missing_ids = [value for value in ids if value not in metadata_index.index]
        if missing_ids:
            raise ValueError(f"CV fold {index}: IDs missing from metadata: {missing_ids[:10]}")
        rows = metadata_index.loc[ids]
        for image_id, image_path, mask_path, (_, row) in zip(ids, images, masks, rows.iterrows()):
            if basename(image_path) != basename(row["image_path"]):
                raise ValueError(f"CV fold {index}: image path mismatch for {image_id}.")
            if basename(mask_path) != basename(row["mask_path"]):
                raise ValueError(f"CV fold {index}: mask path mismatch for {image_id}.")
            for label, path_value in (("image", image_path), ("mask", mask_path)):
                resolved = resolve_dataset_file(path_value)
                if not resolved.is_file():
                    raise FileNotFoundError(
                        f"CV fold {index}: missing {label} file for {image_id}: {resolved}"
                    )
        if len(ids) != EXPECTED_FOLD_COUNTS[index]["total"]:
            raise ValueError(
                f"CV fold {index}: expected {EXPECTED_FOLD_COUNTS[index]['total']} test images, "
                f"found {len(ids)}. Recheck CV split JSON before evaluation."
            )
        all_test_ids.extend(ids)

    if len(all_test_ids) != 526 or len(set(all_test_ids)) != 526:
        raise ValueError(
            "The five CV test folds must partition all 526 image IDs exactly once; "
            f"rows={len(all_test_ids)}, unique={len(set(all_test_ids))}."
        )
    if set(all_test_ids) != set(metadata["specimen_id"]):
        missing = set(metadata["specimen_id"]) - set(all_test_ids)
        extra = set(all_test_ids) - set(metadata["specimen_id"])
        raise ValueError(
            f"CV test IDs do not match metadata. Missing={len(missing)}, extra={len(extra)}."
        )
    return splits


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
    is_corrosion = (tp + fn) > 0
    eps = 1e-7
    if is_corrosion:
        dice = 2.0 * tp / (2.0 * tp + fp + fn + eps)
        iou = tp / (tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
    else:
        dice = iou = precision = recall = np.nan

    return {
        "image_type": "corrosion" if is_corrosion else "background_only",
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "pixel_accuracy": float((tp + tn) / n_pixels),
        "gt_coverage_pct": float(gt_coverage),
        "pred_coverage_pct": float(pred_coverage),
        "coverage_error_pp": float(coverage_error),
        "absolute_coverage_error_pp": float(abs(coverage_error)),
        "ground_truth_corrosion_pixels": int(tp + fn),
        "predicted_corrosion_pixels": int(tp + fp),
        "intersection_pixels": int(tp),
        "false_positive_pixels": int(fp),
        "false_negative_pixels": int(fn),
        "true_negative_pixels": int(tn),
        "clean_image_false_positive": bool((not is_corrosion) and (tp + fp) > 0),
    }


def mean_sample_sd(values: list[float]) -> tuple[float | None, float | None]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return None, None
    return float(array.mean()), float(array.std(ddof=1)) if array.size > 1 else 0.0


class Mask2FormerCVEvaluator:
    def __init__(
        self,
        fold: int,
        checkpoint_dir: Path,
        device: torch.device,
        metadata: pd.DataFrame,
        splits: list[dict[str, Any]],
    ):
        self.fold = int(fold)
        if not 1 <= self.fold <= N_FOLDS:
            raise ValueError(f"fold must be in 1..{N_FOLDS}, got {fold}.")
        self.device = device
        self.metadata = metadata
        self.splits = splits
        self.fold_data: dict[str, Any] = self.splits[self.fold - 1]
        self.checkpoint_path = checkpoint_dir / f"fold{self.fold}_best.pth"
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Mask2Former CV checkpoint not found: {self.checkpoint_path}")
        print(f"Device: {self.device} | Fold: {self.fold} | Model: Mask2Former native Swin-Tiny")
        print(f"Checkpoint: {self.checkpoint_path}")

    def load_model(self) -> tuple[torch.nn.Module, dict[str, Any]]:
        checkpoint = safe_torch_load(self.checkpoint_path)
        if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
            raise KeyError(f"Checkpoint has no model state_dict: {self.checkpoint_path}")
        require_native_checkpoint(checkpoint, self.checkpoint_path)
        model_name = str(MODEL_CONFIGS["mask2former"].get(
            "model_name", "facebook/mask2former-swin-tiny-coco-panoptic"
        ))
        checkpoint_model_name = checkpoint.get("model_name")
        if not checkpoint_model_name:
            raise KeyError(f"Fold {self.fold}: checkpoint is missing required model_name metadata.")
        if str(checkpoint_model_name) != model_name:
            raise ValueError(
                f"Fold {self.fold}: model_name mismatch. Config={model_name!r}, "
                f"checkpoint={checkpoint_model_name!r}."
            )
        checkpoint_fold = checkpoint.get("fold")
        if checkpoint_fold is None or int(checkpoint_fold) != self.fold:
            raise ValueError(
                f"Fold mismatch in checkpoint: expected {self.fold}, found {checkpoint_fold!r}."
            )
        for required_key in ("best_val_loss", "best_val_dice"):
            if required_key not in checkpoint:
                raise KeyError(
                    f"Fold {self.fold}: checkpoint is missing required field {required_key!r}."
                )
        if not math.isfinite(float(checkpoint["best_val_loss"])):
            raise ValueError(f"Fold {self.fold}: checkpoint best_val_loss is not finite.")
        if not math.isfinite(float(checkpoint["best_val_dice"])):
            raise ValueError(f"Fold {self.fold}: checkpoint best_val_dice is not finite.")
        epoch = checkpoint.get("epoch")
        if epoch is None or int(epoch) < 1:
            raise ValueError(f"Fold {self.fold}: checkpoint has invalid one-based epoch {epoch!r}.")

        local_files_only = bool(MODEL_CONFIGS["mask2former"].get("local_files_only", True))
        model = Mask2FormerForUniversalSegmentation.from_pretrained(
            model_name,
            num_labels=2,
            ignore_mismatched_sizes=True,
            local_files_only=local_files_only,
        )
        model.load_state_dict(checkpoint["model"], strict=True)
        model.to(self.device).eval()
        print(f"Checkpoint epoch: {int(epoch)}")  # Trainer stores a one-based epoch.
        print(f"Checkpoint best_val_loss: {float(checkpoint['best_val_loss']):.6f}")
        print(f"Checkpoint best_val_dice: {float(checkpoint['best_val_dice']) * 100.0:.2f}%")
        return model, checkpoint

    def evaluate(self) -> tuple[dict[str, Any], pd.DataFrame]:
        assert self.fold_data is not None
        test = self.fold_data["test"]
        ids = [str(x).strip() for x in test["specimens"]]
        indexed = self.metadata.set_index("specimen_id", drop=False)
        test_meta = indexed.loc[ids].reset_index(drop=True)
        # The split JSON is authoritative for row order; check paths before passing
        # them to the project's CorrosionDataset, which resolves relative paths
        # beneath dataset/.
        dataset = CorrosionDataset(
            [str(x).strip() for x in self.fold_data["test"]["images"]],
            [str(x).strip() for x in self.fold_data["test"]["masks"]],
            transform=get_val_transform(),
        )
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                            pin_memory=(self.device.type == "cuda"))
        model, checkpoint = self.load_model()

        records: list[dict[str, Any]] = []
        sample_index = 0
        with torch.inference_mode():
            for images, masks in tqdm(loader, desc=f"Mask2Former CV fold {self.fold}"):
                images = images.to(self.device, non_blocking=True)
                masks = prepare_binary_masks(masks.to(self.device, non_blocking=True))
                outputs = model(pixel_values=images)
                scores = mask2former_semantic_scores(
                    outputs, target_size=tuple(masks.shape[-2:])
                )
                if scores.ndim != 4 or scores.shape[1] != 2:
                    raise ValueError(
                        f"Expected semantic scores (B,2,H,W), got {tuple(scores.shape)}."
                    )
                if scores.shape[-2:] != masks.shape[-2:]:
                    scores = F.interpolate(scores, size=masks.shape[-2:], mode="bilinear", align_corners=False)
                predictions = scores.argmax(dim=1)
                for prediction, target in zip(predictions, masks):
                    if sample_index >= len(test_meta):
                        raise RuntimeError(f"Fold {self.fold}: DataLoader returned extra images.")
                    row = test_meta.iloc[sample_index]
                    image_id = str(row["specimen_id"])
                    metrics = calculate_image_metrics(prediction, target)
                    records.append({
                        "fold": self.fold,
                        "specimen_id": image_id,
                        "coating": image_id.split("-", 1)[0],
                        "image_path": str(test["images"][sample_index]),
                        "mask_path": str(test["masks"][sample_index]),
                        **metrics,
                    })
                    sample_index += 1
        if sample_index != len(test_meta):
            raise RuntimeError(
                f"Fold {self.fold}: evaluated {sample_index} images; expected {len(test_meta)}."
            )

        per_image = pd.DataFrame(records)
        corrosion = per_image[per_image["image_type"] == "corrosion"]
        background = per_image[per_image["image_type"] == "background_only"]
        observed = {
            "total": int(len(per_image)),
            "corrosion": int(len(corrosion)),
            "background_only": int(len(background)),
        }
        expected = EXPECTED_FOLD_COUNTS[self.fold]
        if observed != expected:
            raise RuntimeError(f"Fold {self.fold}: expected counts {expected}, observed {observed}.")

        result = {
            "fold": self.fold,
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "checkpoint_best_val_loss": float(checkpoint["best_val_loss"]),
            "checkpoint_best_val_dice_corrosion_only": float(checkpoint["best_val_dice"]),
            "n_total": observed["total"],
            "n_corroded": observed["corrosion"],
            "n_background": observed["background_only"],
            "dice_corroded_image_mean": float(corrosion["dice"].mean()),
            "iou_corroded_image_mean": float(corrosion["iou"].mean()),
            "precision_corroded_image_mean": float(corrosion["precision"].mean()),
            "recall_corroded_image_mean": float(corrosion["recall"].mean()),
            "coverage_mae_all_image_mean_pp": float(per_image["absolute_coverage_error_pp"].mean()),
            "coverage_bias_all_image_mean_pp": float(per_image["coverage_error_pp"].mean()),
        }

        print(f"\n{'=' * 70}\nMask2Former – Fold {self.fold} [5-FOLD CV]\n{'=' * 70}")
        print(
            f"Images: {result['n_total']} total | {result['n_corroded']} corrosion | "
            f"{result['n_background']} background-only"
        )
        for metric in ("dice", "iou", "precision", "recall"):
            print(f"{metric.capitalize():<12}: {result[f'{metric}_corroded_image_mean'] * 100.0:.2f}%")
        print(f"Coverage MAE : {result['coverage_mae_all_image_mean_pp']:.4f} pp (all images)")
        print(f"Coverage bias: {result['coverage_bias_all_image_mean_pp']:+.4f} pp (all images)")
        return result, per_image


def build_overall_summary(fold_results: list[dict[str, Any]], all_per_image: pd.DataFrame) -> dict[str, Any]:
    corrosion = all_per_image[all_per_image["image_type"] == "corrosion"]
    background = all_per_image[all_per_image["image_type"] == "background_only"]
    summary: dict[str, Any] = {
        "n_folds_expected": N_FOLDS,
        "n_folds_evaluated": len(fold_results),
        "complete_5fold_cv": len(fold_results) == N_FOLDS,
        "n_total": int(len(all_per_image)),
        "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
    }
    for metric in ("dice", "iou", "precision", "recall"):
        fold_mean, fold_sd = mean_sample_sd(
            [row[f"{metric}_corroded_image_mean"] for row in fold_results]
        )
        summary[f"{metric}_macro_fold_mean_pct"] = fold_mean * 100.0 if fold_mean is not None else None
        summary[f"{metric}_macro_fold_sd_pct"] = fold_sd * 100.0 if fold_sd is not None else None
        summary[f"{metric}_imagewise_mean_corroded_pct"] = (
            float(corrosion[metric].mean() * 100.0) if not corrosion.empty else None
        )

    for metric, fold_key, column in (
        ("coverage_mae", "coverage_mae_all_image_mean_pp", "absolute_coverage_error_pp"),
        ("coverage_bias", "coverage_bias_all_image_mean_pp", "coverage_error_pp"),
    ):
        fold_mean, fold_sd = mean_sample_sd([row[fold_key] for row in fold_results])
        summary[f"{metric}_macro_fold_mean_pp"] = fold_mean
        summary[f"{metric}_macro_fold_sd_pp"] = fold_sd
        summary[f"{metric}_imagewise_mean_all_images_pp"] = (
            float(all_per_image[column].mean()) if not all_per_image.empty else None
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate native Mask2Former five-fold CV checkpoints.")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[1, 2, 3, 4, 5])
    parser.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.folds) != len(set(args.folds)):
        raise ValueError("Duplicate fold numbers were supplied.")
    checkpoint_dir = Path(args.checkpoint_dir).expanduser()
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = (BASE_DIR / checkpoint_dir).resolve()
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else checkpoint_dir / "cv_evaluation"
    if not output_dir.is_absolute():
        output_dir = (BASE_DIR / output_dir).resolve()

    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"configs.DEVICE={DEVICE!r}, but CUDA is unavailable.")

    metadata = load_metadata()
    splits = load_and_validate_cv_splits(metadata)
    print(
        f"CV preflight passed: metadata={len(metadata)} rows; "
        "five test folds partition all 526 images exactly once."
    )

    missing_checkpoints = [
        str(checkpoint_dir / f"fold{fold}_best.pth")
        for fold in args.folds
        if not (checkpoint_dir / f"fold{fold}_best.pth").is_file()
    ]
    if missing_checkpoints:
        raise FileNotFoundError(
            "Missing Mask2Former CV checkpoint(s):\n" + "\n".join(missing_checkpoints)
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    fold_results: list[dict[str, Any]] = []
    per_image_frames: list[pd.DataFrame] = []
    for fold in args.folds:
        evaluator = Mask2FormerCVEvaluator(
            fold=fold, checkpoint_dir=checkpoint_dir, device=device,
            metadata=metadata, splits=splits,
        )
        result, per_image = evaluator.evaluate()
        fold_results.append(result)
        per_image_frames.append(per_image)
        fold_dir = output_dir / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        per_image.to_csv(fold_dir / "eval_per_image.csv", index=False)
        with (fold_dir / "eval_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)

    all_per_image = pd.concat(per_image_frames, ignore_index=True)
    if all_per_image["specimen_id"].duplicated().any():
        duplicated = all_per_image.loc[all_per_image["specimen_id"].duplicated(), "specimen_id"].tolist()
        raise RuntimeError(f"Duplicate image IDs across evaluated folds: {duplicated[:10]}.")

    summary = build_overall_summary(fold_results, all_per_image)
    if set(args.folds) == set(range(1, N_FOLDS + 1)):
        observed = {"total": len(all_per_image), "corrosion": int((all_per_image.image_type == "corrosion").sum()),
                    "background_only": int((all_per_image.image_type == "background_only").sum())}
        if observed != EXPECTED_FULL_COUNTS:
            raise RuntimeError(f"Completed CV expected counts {EXPECTED_FULL_COUNTS}; observed {observed}.")

    all_csv = output_dir / "eval_per_image_all_folds.csv"
    fold_csv = output_dir / "eval_fold_summary.csv"
    summary_json = output_dir / "eval_summary.json"
    all_per_image.to_csv(all_csv, index=False)
    pd.DataFrame(fold_results).to_csv(fold_csv, index=False)
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump({"overall": summary, "fold_results": fold_results}, handle, indent=2, ensure_ascii=False, allow_nan=False)
    # Preserve the legacy-compatible fold-summary location used by earlier
    # Mask2Former analysis scripts; this file contains the new Option-B metrics.
    legacy_summary = checkpoint_dir / "results_segmentation.json"
    with legacy_summary.open("w", encoding="utf-8") as handle:
        json.dump(fold_results, handle, indent=2, ensure_ascii=False, allow_nan=False)

    print("\n" + "=" * 76)
    print("Mask2Former – CV SUMMARY")
    print("=" * 76)
    print(f"Folds evaluated: {len(fold_results)}/{N_FOLDS} | Complete: {summary['complete_5fold_cv']}")
    print(
        f"Images: {summary['n_total']} total | {summary['n_corroded']} corrosion | "
        f"{summary['n_background']} background-only"
    )
    print("\nMacro-fold mean ± sample SD (%), overlap metrics on corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        print(f"  {metric.capitalize():<10}: {summary[f'{metric}_macro_fold_mean_pct']:.2f} ± {summary[f'{metric}_macro_fold_sd_pct']:.2f}%")
    print("\nImage-wise mean (%), overlap metrics on corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        print(f"  {metric.capitalize():<10}: {summary[f'{metric}_imagewise_mean_corroded_pct']:.2f}%")
    print("\nCoverage metrics (all evaluated images, including background-only):")
    print(f"  MAE macro-fold mean ± SD: {summary['coverage_mae_macro_fold_mean_pp']:.4f} ± {summary['coverage_mae_macro_fold_sd_pp']:.4f} pp")
    print(f"  MAE image-wise mean: {summary['coverage_mae_imagewise_mean_all_images_pp']:.4f} pp")
    print(f"  Bias macro-fold mean ± SD: {summary['coverage_bias_macro_fold_mean_pp']:+.4f} ± {summary['coverage_bias_macro_fold_sd_pp']:.4f} pp")
    print(f"  Bias image-wise mean: {summary['coverage_bias_imagewise_mean_all_images_pp']:+.4f} pp")
    print("\nSaved outputs:")
    print(f"  Per-image CSV: {all_csv}")
    print(f"  Fold summary CSV: {fold_csv}")
    print(f"  Overall summary JSON: {summary_json}")
    print(f"  Legacy-compatible fold JSON: {legacy_summary}")


if __name__ == "__main__":
    main()
