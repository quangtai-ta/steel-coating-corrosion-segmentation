"""Evaluate DeepLabV3+ on the five grouped-CV test folds.

Foreground overlap metrics (Dice/IoU/precision/recall) are averaged over
corrosion-containing images only. Coverage MAE and signed coverage bias are
computed over every test image, including the 20 background-only images.
The checkpoint directory follows train_deeplabv3plus_ddp_checked_final.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Keep the same project layout convention as the original evaluators.
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from configs import CV_SPLITS_PATH, DEVICE, METADATA_PATH, MODEL_CONFIGS, SAVE_DIR  # noqa: E402
from shared_utils.augmentation import get_val_transform  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402

N_EXPECTED_FOLDS = 5
EXPECTED_FULL_CV_COUNTS = {"total": 526, "corrosion": 506, "background_only": 20}
EXPECTED_FOLD_TEST_COUNTS = {1: 114, 2: 107, 3: 95, 4: 114, 5: 96}
EXPECTED_FOLD_CORROSION_COUNTS = {1: 110, 2: 103, 3: 91, 4: 110, 5: 92}
EXPECTED_FOLD_BACKGROUND_COUNTS = {1: 4, 2: 4, 3: 4, 4: 4, 5: 4}


def safe_torch_load(path: Path, device: torch.device) -> Any:
    """Load checkpoints on CPU/GPU across PyTorch versions."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def prepare_binary_masks(masks: torch.Tensor) -> torch.Tensor:
    """Normalize dataset masks to binary LongTensor (B,H,W)."""
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3:
        raise ValueError(f"Expected masks with shape (B,H,W), got {tuple(masks.shape)}")
    if masks.is_floating_point():
        masks = masks.round()
    masks = masks.to(dtype=torch.long)
    values = set(int(v) for v in torch.unique(masks).detach().cpu().tolist())
    if not values.issubset({0, 1}):
        raise ValueError(f"Expected binary GT mask values {{0,1}}, got {sorted(values)}")
    return masks


def calculate_image_metrics(prediction: torch.Tensor, target: torch.Tensor) -> Dict[str, Any]:
    """Calculate per-image foreground metrics and mask-derived coverage.

    The Dice/IoU/Precision/Recall definitions and epsilon (1e-7) match the
    project's shared_utils.compute_metrics implementation for class 1.
    Coverage errors are expressed in percentage points (pp).
    """
    if prediction.ndim != 2 or target.ndim != 2:
        raise ValueError(
            f"Expected 2D prediction/target, got {tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction/GT size mismatch: {tuple(prediction.shape)} vs {tuple(target.shape)}"
        )

    pred = prediction == 1
    gt = target == 1
    tp = int((pred & gt).sum().item())
    fp = int((pred & ~gt).sum().item())
    fn = int((~pred & gt).sum().item())
    tn = int((~pred & ~gt).sum().item())
    total_pixels = int(target.numel())
    if total_pixels <= 0:
        raise ValueError("Encountered an empty mask tensor with zero pixels")

    eps = 1e-7
    pred_count = tp + fp
    target_count = tp + fn
    pred_coverage_pct = 100.0 * pred_count / total_pixels
    gt_coverage_pct = 100.0 * target_count / total_pixels
    coverage_error_pp = pred_coverage_pct - gt_coverage_pct
    has_corrosion = target_count > 0

    return {
        "image_type": "corrosion" if has_corrosion else "background_only",
        "dice": float(2.0 * tp / (2.0 * tp + fp + fn + eps)),
        "iou": float(tp / (tp + fp + fn + eps)),
        "precision": float(tp / (tp + fp + eps)),
        "recall": float(tp / (tp + fn + eps)),
        "pixel_accuracy": float((tp + tn) / total_pixels),
        "gt_coverage_pct": float(gt_coverage_pct),
        "pred_coverage_pct": float(pred_coverage_pct),
        "coverage_error_pp": float(coverage_error_pp),
        "absolute_coverage_error_pp": float(abs(coverage_error_pp)),
        "ground_truth_corrosion_pixels": int(target_count),
        "predicted_corrosion_pixels": int(pred_count),
        "intersection_pixels": int(tp),
        "false_positive_pixels": int(fp),
        "false_negative_pixels": int(fn),
        "true_negative_pixels": int(tn),
        "clean_image_false_positive": bool((not has_corrosion) and pred_count > 0),
    }


class CheckpointNotFoundError(FileNotFoundError):
    """Raised only when a requested model checkpoint is absent."""


class BaseExtendedCVEvaluator:
    """Shared dataset alignment, evaluation and output logic."""

    MODEL_KEY = ""
    MODEL_SUBDIR = ""
    MODEL_DISPLAY = ""

    def __init__(self, fold: int = 1, checkpoint_path: Optional[Union[str, Path]] = None):
        if not 1 <= int(fold) <= N_EXPECTED_FOLDS:
            raise ValueError(f"fold must be from 1 to {N_EXPECTED_FOLDS}; got {fold}")
        self.fold = int(fold)
        self.device = torch.device(DEVICE)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"DEVICE is set to {self.device}, but CUDA is unavailable")

        split_path = Path(CV_SPLITS_PATH)
        if not split_path.is_absolute():
            split_path = BASE_DIR / split_path
        if not split_path.is_file():
            raise FileNotFoundError(f"CV split JSON not found: {split_path}")
        with split_path.open("r", encoding="utf-8") as handle:
            self.cv_splits = json.load(handle)
        if not isinstance(self.cv_splits, list) or len(self.cv_splits) != N_EXPECTED_FOLDS:
            raise ValueError(f"Expected exactly {N_EXPECTED_FOLDS} folds in {split_path}")
        self.fold_data = self.cv_splits[self.fold - 1]

        metadata_path = Path(METADATA_PATH)
        if not metadata_path.is_absolute():
            metadata_path = BASE_DIR / metadata_path
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")
        self.metadata = pd.read_csv(metadata_path)
        required = {"specimen_id", "image_path", "mask_path"}
        missing = required - set(self.metadata.columns)
        if missing:
            raise ValueError(f"Metadata is missing columns: {sorted(missing)}")
        self.metadata = self.metadata.copy()
        self.metadata["specimen_id"] = self.metadata["specimen_id"].astype(str).str.strip()
        if self.metadata["specimen_id"].duplicated().any():
            duplicates = self.metadata.loc[
                self.metadata["specimen_id"].duplicated(keep=False), "specimen_id"
            ].head(10).tolist()
            raise ValueError(f"Metadata specimen_id must identify individual images uniquely; duplicates: {duplicates}")

        if checkpoint_path is None:
            # Match train_deeplabv3plus_ddp_checked_final.py:
            # checkpoints are written under SAVE_DIR/deeplabv3plus_cv_checked_final.
            save_root = Path(SAVE_DIR)
            if not save_root.is_absolute():
                save_root = BASE_DIR / save_root
            checkpoint_subdir = getattr(
                self, "CHECKPOINT_SUBDIR", self.MODEL_SUBDIR
            )
            checkpoint_path = (
                save_root / checkpoint_subdir / f"fold{self.fold}_best.pth"
            )
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise CheckpointNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self.test_meta: Optional[pd.DataFrame] = None
        print(f"Device: {self.device} | Fold: {self.fold} | Model: {self.MODEL_DISPLAY}")
        print(f"Checkpoint: {self.checkpoint_path}")

    @staticmethod
    def _basename(value: Any) -> str:
        return str(value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()

    def _get_test_loader(self) -> Optional[DataLoader]:
        test_section = self.fold_data.get("test")
        if not isinstance(test_section, dict) or "specimens" not in test_section:
            raise KeyError(f"Fold {self.fold}: test/specimens is absent from CV split JSON")

        test_ids = [str(value).strip() for value in test_section["specimens"]]
        if not test_ids:
            return None
        if len(test_ids) != len(set(test_ids)):
            raise ValueError(f"Fold {self.fold}: duplicate image IDs in test/specimens")

        indexed = self.metadata.set_index("specimen_id", drop=False)
        missing_ids = [value for value in test_ids if value not in indexed.index]
        if missing_ids:
            raise ValueError(f"Fold {self.fold}: image IDs missing from metadata: {missing_ids[:10]}")
        test_meta = indexed.loc[test_ids].reset_index(drop=True)

        # Validate image/mask arrays in the split file when present, and retain
        # the exact split order so that per-image predictions cannot be mislabelled.
        for split_key, metadata_key in (("images", "image_path"), ("masks", "mask_path")):
            split_paths = test_section.get(split_key)
            if split_paths is None:
                continue
            if len(split_paths) != len(test_meta):
                raise ValueError(
                    f"Fold {self.fold}: test/{split_key} has {len(split_paths)} entries, "
                    f"but test/specimens has {len(test_meta)}"
                )
            for image_id, split_path, metadata_path in zip(
                test_ids, split_paths, test_meta[metadata_key].tolist()
            ):
                if self._basename(split_path) != self._basename(metadata_path):
                    raise ValueError(
                        f"Fold {self.fold}: {split_key} path mismatch for {image_id}: "
                        f"split={split_path!r}; metadata={metadata_path!r}"
                    )

        self.test_meta = test_meta
        print(f"Test images: {len(test_meta)} (aligned to CV JSON order)")
        dataset = CorrosionDataset(
            test_meta["image_path"].tolist(),
            test_meta["mask_path"].tolist(),
            transform=get_val_transform(),
        )
        return DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

    def _load_model(self) -> torch.nn.Module:
        raise NotImplementedError

    def _forward_logits(
        self, model: torch.nn.Module, images: torch.Tensor, target_size: Tuple[int, int]
    ) -> torch.Tensor:
        raise NotImplementedError

    def evaluate(self) -> Tuple[Dict[str, Any], pd.DataFrame]:
        model = self._load_model()
        loader = self._get_test_loader()
        if loader is None or self.test_meta is None:
            raise RuntimeError(f"Fold {self.fold}: empty test set")

        records: List[Dict[str, Any]] = []
        sample_index = 0
        with torch.inference_mode():
            for images, masks in tqdm(loader, desc=f"{self.MODEL_DISPLAY} CV fold {self.fold}"):
                images = images.to(self.device, non_blocking=True)
                masks = prepare_binary_masks(masks.to(self.device, non_blocking=True))
                logits = self._forward_logits(model, images, tuple(masks.shape[-2:]))

                if logits.ndim != 4 or logits.shape[1] != 2:
                    raise ValueError(
                        f"{self.MODEL_DISPLAY}: expected two-channel logits/scores (B,2,H,W), "
                        f"got {tuple(logits.shape)}"
                    )
                if logits.shape[-2:] != masks.shape[-2:]:
                    logits = F.interpolate(
                        logits, size=masks.shape[-2:], mode="bilinear", align_corners=False
                    )
                predictions = torch.argmax(logits, dim=1)

                for prediction, target in zip(predictions, masks):
                    if sample_index >= len(self.test_meta):
                        raise RuntimeError(f"Fold {self.fold}: DataLoader returned extra samples")
                    row = self.test_meta.iloc[sample_index]
                    image_id = str(row["specimen_id"])
                    image_metrics = calculate_image_metrics(prediction, target)
                    record: Dict[str, Any] = {
                        "fold": self.fold,
                        "specimen_id": image_id,
                        "coating": image_id.split("-", 1)[0],
                        "image_path": str(row["image_path"]),
                        "mask_path": str(row["mask_path"]),
                        **image_metrics,
                    }
                    # Undefined/irrelevant foreground metrics on empty GT masks
                    # are represented as NaN in per-image CSV, never averaged.
                    if image_metrics["image_type"] == "background_only":
                        for key in ("dice", "iou", "precision", "recall"):
                            record[key] = np.nan
                    records.append(record)
                    sample_index += 1

        if sample_index != len(self.test_meta):
            raise RuntimeError(
                f"Fold {self.fold}: evaluated {sample_index} images, expected {len(self.test_meta)}"
            )

        per_image = pd.DataFrame(records)
        corrosion = per_image[per_image["image_type"] == "corrosion"]
        background = per_image[per_image["image_type"] == "background_only"]
        if corrosion.empty:
            raise RuntimeError(f"Fold {self.fold}: no corrosion-containing test images")

        observed_counts = {
            "total": int(len(per_image)),
            "corrosion": int(len(corrosion)),
            "background_only": int(len(background)),
        }
        expected_counts = {
            "total": EXPECTED_FOLD_TEST_COUNTS[self.fold],
            "corrosion": EXPECTED_FOLD_CORROSION_COUNTS[self.fold],
            "background_only": EXPECTED_FOLD_BACKGROUND_COUNTS[self.fold],
        }
        if observed_counts != expected_counts:
            raise RuntimeError(
                f"Fold {self.fold}: expected image counts {expected_counts}, "
                f"observed {observed_counts}. Check the CV split JSON and metadata."
            )

        result: Dict[str, Any] = {
            "fold": self.fold,
            "n_total": observed_counts["total"],
            "n_corroded": observed_counts["corrosion"],
            "n_background": observed_counts["background_only"],
            "dice_corroded_image_mean": float(corrosion["dice"].mean()),
            "iou_corroded_image_mean": float(corrosion["iou"].mean()),
            "precision_corroded_image_mean": float(corrosion["precision"].mean()),
            "recall_corroded_image_mean": float(corrosion["recall"].mean()),
            "coverage_mae_all_image_mean_pp": float(per_image["absolute_coverage_error_pp"].mean()),
            "coverage_bias_all_image_mean_pp": float(per_image["coverage_error_pp"].mean()),
        }

        print(f"\n{'=' * 68}")
        print(f"{self.MODEL_DISPLAY} – Fold {self.fold} [5-FOLD CV]")
        print(f"{'=' * 68}")
        print(f"Images: {result['n_total']} total | {result['n_corroded']} corrosion | {result['n_background']} background-only")
        for metric in ("dice", "iou", "precision", "recall"):
            print(
                f"{metric.capitalize():<12}: "
                f"{result[f'{metric}_corroded_image_mean'] * 100.0:.2f}% "
                "(corrosion images)"
            )
        print(f"Coverage MAE : {result['coverage_mae_all_image_mean_pp']:.4f} pp (all images)")
        print(f"Coverage bias: {result['coverage_bias_all_image_mean_pp']:+.4f} pp (all images)")
        return result, per_image


def mean_and_sample_sd(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
    clean = np.asarray(
        [float(value) for value in values if value is not None and np.isfinite(float(value))],
        dtype=float,
    )
    if clean.size == 0:
        return None, None
    return float(clean.mean()), float(clean.std(ddof=1)) if clean.size > 1 else 0.0


def build_overall_summary(
    fold_results: List[Dict[str, Any]], per_image: pd.DataFrame, missing_folds: List[int]
) -> Dict[str, Any]:
    """Build macro-fold and image-wise summaries with explicit populations."""
    corrosion = per_image[per_image["image_type"] == "corrosion"]
    background = per_image[per_image["image_type"] == "background_only"]
    complete = len(fold_results) == N_EXPECTED_FOLDS and not missing_folds
    summary: Dict[str, Any] = {
        "n_folds_expected": N_EXPECTED_FOLDS,
        "n_folds_evaluated": int(len(fold_results)),
        "complete_5fold_cv": bool(complete),
        "missing_folds": list(missing_folds),
        "n_total": int(len(per_image)),
        "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
    }

    for metric in ("dice", "iou", "precision", "recall"):
        fold_values = [r[f"{metric}_corroded_image_mean"] for r in fold_results]
        mean_value, sd_value = mean_and_sample_sd(fold_values)
        summary[f"{metric}_macro_fold_mean_pct"] = mean_value * 100.0 if mean_value is not None else None
        summary[f"{metric}_macro_fold_sd_pct"] = sd_value * 100.0 if sd_value is not None else None
        summary[f"{metric}_imagewise_mean_corroded_pct"] = (
            float(corrosion[metric].mean() * 100.0) if not corrosion.empty else None
        )

    for source_key, prefix in (
        ("coverage_mae_all_image_mean_pp", "coverage_mae"),
        ("coverage_bias_all_image_mean_pp", "coverage_bias"),
    ):
        mean_value, sd_value = mean_and_sample_sd([r[source_key] for r in fold_results])
        summary[f"{prefix}_macro_fold_mean_pp"] = mean_value
        summary[f"{prefix}_macro_fold_sd_pp"] = sd_value

    # Image-wise coverage means include all 526 images, including background-only.
    summary["coverage_mae_imagewise_mean_all_images_pp"] = (
        float(per_image["absolute_coverage_error_pp"].mean()) if not per_image.empty else None
    )
    summary["coverage_bias_imagewise_mean_all_images_pp"] = (
        float(per_image["coverage_error_pp"].mean()) if not per_image.empty else None
    )
    return summary


def run_all_folds(evaluator_class: type[BaseExtendedCVEvaluator]) -> None:
    model_subdir = evaluator_class.MODEL_SUBDIR
    save_root = Path(SAVE_DIR)
    if not save_root.is_absolute():
        save_root = BASE_DIR / save_root
    model_root = save_root / model_subdir
    output_root = model_root / "cv_evaluation"
    output_root.mkdir(parents=True, exist_ok=True)

    fold_results: List[Dict[str, Any]] = []
    per_image_frames: List[pd.DataFrame] = []
    missing_folds: List[int] = []

    for fold in range(1, N_EXPECTED_FOLDS + 1):
        try:
            evaluator = evaluator_class(fold=fold)
            result, per_image = evaluator.evaluate()
            fold_results.append(result)
            per_image_frames.append(per_image)
            fold_dir = output_root / f"fold{fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            per_image.to_csv(fold_dir / "eval_per_image.csv", index=False)
            with (fold_dir / "eval_summary.json").open("w", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2, ensure_ascii=False, allow_nan=False)
        except CheckpointNotFoundError as exc:
            print(f"[Missing checkpoint] Fold {fold}: {exc}")
            missing_folds.append(fold)

    if not fold_results:
        raise SystemExit("No folds were evaluated. Check model checkpoints and project configuration.")

    all_per_image = pd.concat(per_image_frames, ignore_index=True)
    duplicate_ids = all_per_image.loc[
        all_per_image["specimen_id"].duplicated(keep=False), "specimen_id"
    ].tolist()
    if duplicate_ids:
        raise RuntimeError(f"Duplicate test image IDs across CV folds: {duplicate_ids[:10]}")

    summary = build_overall_summary(fold_results, all_per_image, missing_folds)
    if summary["complete_5fold_cv"]:
        observed = {
            "total": summary["n_total"],
            "corrosion": summary["n_corroded"],
            "background_only": summary["n_background"],
        }
        if observed != EXPECTED_FULL_CV_COUNTS:
            raise RuntimeError(
                f"Completed 5-fold evaluation expected counts {EXPECTED_FULL_CV_COUNTS}, observed {observed}"
            )

    all_per_image_path = output_root / "eval_per_image_all_folds.csv"
    fold_summary_path = output_root / "eval_fold_summary.csv"
    summary_path = output_root / "eval_summary.json"
    all_per_image.to_csv(all_per_image_path, index=False)
    pd.DataFrame(fold_results).to_csv(fold_summary_path, index=False)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump({"overall": summary, "fold_results": fold_results}, handle, indent=2, ensure_ascii=False, allow_nan=False)

    # Keep the legacy file name/shape for compatibility with existing analysis code.
    legacy_path = model_root / "results_segmentation.json"
    with legacy_path.open("w", encoding="utf-8") as handle:
        json.dump(fold_results, handle, indent=2, ensure_ascii=False, allow_nan=False)

    print("\n" + "=" * 76)
    print(f"{evaluator_class.MODEL_DISPLAY} – 5-FOLD CV SUMMARY")
    print("=" * 76)
    print(
        f"Folds evaluated: {summary['n_folds_evaluated']}/{N_EXPECTED_FOLDS} | "
        f"Complete: {summary['complete_5fold_cv']}"
    )
    if missing_folds:
        print(f"Missing folds: {missing_folds}")
    print(
        f"Images: {summary['n_total']} total | {summary['n_corroded']} corrosion | "
        f"{summary['n_background']} background-only"
    )
    print("\nMacro-fold mean ± sample SD (%), overlap metrics on corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        mean_value = summary[f"{metric}_macro_fold_mean_pct"]
        sd_value = summary[f"{metric}_macro_fold_sd_pct"]
        if mean_value is not None:
            print(f"  {metric.capitalize():<10}: {mean_value:.2f} ± {sd_value:.2f}%")
    print("\nImage-wise mean (%), overlap metrics on corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        value = summary[f"{metric}_imagewise_mean_corroded_pct"]
        if value is not None:
            print(f"  {metric.capitalize():<10}: {value:.2f}%")
    print("\nCoverage metrics (all test images, including background-only):")
    print(
        f"  MAE macro-fold mean ± SD: {summary['coverage_mae_macro_fold_mean_pp']:.4f} ± "
        f"{summary['coverage_mae_macro_fold_sd_pp']:.4f} pp"
    )
    print(
        f"  MAE image-wise mean: {summary['coverage_mae_imagewise_mean_all_images_pp']:.4f} pp"
    )
    print(
        f"  Bias macro-fold mean ± SD: {summary['coverage_bias_macro_fold_mean_pp']:+.4f} ± "
        f"{summary['coverage_bias_macro_fold_sd_pp']:.4f} pp"
    )
    print(
        f"  Bias image-wise mean: {summary['coverage_bias_imagewise_mean_all_images_pp']:+.4f} pp"
    )
    print("\nSaved outputs:")
    print(f"  Per-image CSV: {all_per_image_path}")
    print(f"  Fold summary CSV: {fold_summary_path}")
    print(f"  Overall summary JSON: {summary_path}")
    print(f"  Legacy-compatible fold JSON: {legacy_path}")

import segmentation_models_pytorch as smp


class DeepLabV3PlusExtendedCVEvaluator(BaseExtendedCVEvaluator):
    MODEL_KEY = "deeplabv3plus"
    # Evaluation outputs are kept separate from training checkpoints.
    MODEL_SUBDIR = "deeplabv3plus_cv_checked_final"
    CHECKPOINT_SUBDIR = "deeplabv3plus_cv_checked_final"
    MODEL_DISPLAY = "DeepLabV3+"

    def _load_model(self) -> torch.nn.Module:
        backbone = MODEL_CONFIGS["deeplabv3plus"].get("backbone", "mobilenet_v2")
        model = smp.DeepLabV3Plus(
            encoder_name=backbone,
            encoder_weights=None,
            in_channels=3,
            classes=2,
        )
        checkpoint = safe_torch_load(self.checkpoint_path, self.device)
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise KeyError(
                f"Checkpoint must contain a 'model' state dict: {self.checkpoint_path}"
            )

        # Validate metadata written by train_deeplabv3plus_ddp_checked_final.py.
        checkpoint_fold = checkpoint.get("fold")
        if checkpoint_fold is None or int(checkpoint_fold) != self.fold:
            raise ValueError(
                f"Checkpoint fold mismatch: evaluator fold={self.fold}, "
                f"checkpoint fold={checkpoint_fold!r}, file={self.checkpoint_path}"
            )
        checkpoint_epoch = checkpoint.get("epoch")
        if checkpoint_epoch is None or int(checkpoint_epoch) < 1:
            raise ValueError(
                f"Checkpoint must contain a valid one-based epoch; "
                f"found {checkpoint_epoch!r} in {self.checkpoint_path}"
            )
        expected_selection = "lowest_sample_weighted_validation_loss"
        if checkpoint.get("checkpoint_selection") != expected_selection:
            raise ValueError(
                "Unexpected DeepLabV3+ CV checkpoint selection rule: "
                f"{checkpoint.get('checkpoint_selection')!r}; expected {expected_selection!r}."
            )
        expected_validation_metric = "sample_weighted_cross_entropy_no_padding"
        if checkpoint.get("validation_metric") != expected_validation_metric:
            raise ValueError(
                "Unexpected DeepLabV3+ CV validation metric: "
                f"{checkpoint.get('validation_metric')!r}; "
                f"expected {expected_validation_metric!r}."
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
        # Trainer and evaluator instantiate the same SMP architecture; strict=True
        # prevents silently ignoring missing or unexpected model parameters.
        model.load_state_dict(state_dict, strict=True)
        model.to(self.device).eval()
        print(f"Checkpoint epoch: {int(checkpoint_epoch)}")
        if "best_val_loss" in checkpoint:
            print(f"Checkpoint best_val_loss: {float(checkpoint['best_val_loss']):.6f}")
        return model

    def _forward_logits(self, model, images, target_size):
        return model(images)


if __name__ == "__main__":
    run_all_folds(DeepLabV3PlusExtendedCVEvaluator)
