"""Evaluate SegFormer single-task 5-fold cross-validation.

The original evaluation protocol is preserved:
- Dice, IoU, Precision and Recall are computed only on images whose GT mask
  contains corrosion.
- Pixel accuracy is retained in per-image CSV files for auditability but is
  not included in the main summary metrics.

Additional mask-derived coverage evaluation:
- GT and predicted coverage are calculated from binary masks at the same
  evaluation resolution (the 640 x 640 validation transform).
- Coverage MAE and signed bias are calculated over every test image,
  including background-only images (526 images in a complete 5-fold run).
- Dice, IoU, Precision and Recall are averaged over corrosion-containing
  images only (506 images in a complete 5-fold run).
- Per-image records, fold summaries and overall summaries are exported.

IMPORTANT:
- This script does NOT use metadata['rust_percentage'].
- It does NOT retrain or modify model checkpoints.
- It assumes the same project layout and configs used by the original
  eval_segformer.py script.

Run from the same environment and location as the original evaluator:
    python eval_segformer_cv_extended.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import SegformerConfig, SegformerForSemanticSegmentation


def find_project_root() -> Path:
    """Locate the project root containing shared_utils and the configs module/package."""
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
        "Could not locate project root containing shared_utils/ and configs.py or configs/. "
        "Place this evaluator in the project root or one of its subdirectories."
    )


BASE_DIR = find_project_root()
sys.path.insert(0, str(BASE_DIR))


def resolve_project_file(value: Any, label: str) -> Path:
    """Resolve a config file using the same cwd/project-root convention as training."""
    path = Path(str(value)).expanduser()
    candidates = (path,) if path.is_absolute() else (Path.cwd() / path, BASE_DIR / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find {label} {value!r}. Checked: "
        + "; ".join(str(candidate) for candidate in candidates)
    )


def resolve_project_output(value: Union[Path, str]) -> Path:
    """Resolve relative output paths against the project root, like the trainer."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()

from configs import (  # noqa: E402
    METADATA_PATH,
    CV_SPLITS_PATH,
    DEVICE,
    SAVE_DIR,
    MODEL_CONFIGS,
)
from shared_utils import compute_metrics  # noqa: E402
from shared_utils.dataset import CorrosionDataset  # noqa: E402
from shared_utils.augmentation import get_val_transform  # noqa: E402


N_EXPECTED_FOLDS = 5
EXPECTED_FULL_CV_COUNTS = {
    "total": 526,
    "corrosion": 506,
    "background_only": 20,
}
EXPECTED_FOLD_COUNTS = {
    1: {"total": 114, "corrosion": 110, "background_only": 4},
    2: {"total": 107, "corrosion": 103, "background_only": 4},
    3: {"total": 95, "corrosion": 91, "background_only": 4},
    4: {"total": 114, "corrosion": 110, "background_only": 4},
    5: {"total": 96, "corrosion": 92, "background_only": 4},
}

# Must match train_segformer_ddp_final.py DEFAULT_OUTPUT_DIR exactly.
DEFAULT_CHECKPOINT_DIR = resolve_project_output(Path(SAVE_DIR) / "segformer_cv_corrected_loss")
DEFAULT_EVALUATION_DIR = DEFAULT_CHECKPOINT_DIR / "cv_evaluation"


class SegFormerEvaluator:
    """Evaluate one SegFormer CV fold and export per-image metrics."""

    def __init__(self, fold: int = 1, checkpoint_path: Optional[Union[Path, str]] = None):
        if not 1 <= int(fold) <= N_EXPECTED_FOLDS:
            raise ValueError(f"fold must be between 1 and {N_EXPECTED_FOLDS}, got {fold}.")

        self.device = torch.device(DEVICE)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"DEVICE is set to {self.device}, but CUDA is not available.")

        self.fold = int(fold)

        self.cv_splits_path = resolve_project_file(CV_SPLITS_PATH, "CV split JSON")
        self.metadata_path = resolve_project_file(METADATA_PATH, "metadata CSV")
        with self.cv_splits_path.open("r", encoding="utf-8") as f:
            self.cv_splits = json.load(f)

        if not isinstance(self.cv_splits, list) or len(self.cv_splits) != N_EXPECTED_FOLDS:
            raise ValueError(
                f"CV_SPLITS_PATH must contain exactly {N_EXPECTED_FOLDS} folds; "
                f"found {len(self.cv_splits) if isinstance(self.cv_splits, list) else type(self.cv_splits)}."
            )
        fold_lookup = {}
        for item in self.cv_splits:
            if not isinstance(item, dict) or "fold" not in item:
                raise ValueError("Every CV split entry must be a dictionary with a zero-based 'fold' field.")
            fold_number = int(item["fold"]) + 1
            if fold_number in fold_lookup:
                raise ValueError(f"Duplicate fold index in CV_SPLITS_PATH: {fold_number}.")
            fold_lookup[fold_number] = item
        if set(fold_lookup) != set(range(1, N_EXPECTED_FOLDS + 1)):
            raise ValueError(
                "CV split JSON must contain zero-based fold fields 0,1,2,3,4; "
                f"found {sorted(number - 1 for number in fold_lookup)}."
            )
        self.fold_data = fold_lookup[self.fold]
        self.metadata = pd.read_csv(self.metadata_path)

        required_columns = {"specimen_id", "image_path", "mask_path"}
        missing_columns = required_columns - set(self.metadata.columns)
        if missing_columns:
            raise ValueError(
                f"Metadata is missing required columns: {sorted(missing_columns)}"
            )

        self.metadata = self.metadata.copy()
        self.metadata["specimen_id"] = self.metadata["specimen_id"].astype(str).str.strip()
        if self.metadata["specimen_id"].duplicated().any():
            duplicated = self.metadata.loc[
                self.metadata["specimen_id"].duplicated(), "specimen_id"
            ].tolist()
            raise ValueError(f"Duplicate specimen_id values in metadata: {duplicated[:10]}")

        if checkpoint_path is None:
            checkpoint_path = DEFAULT_CHECKPOINT_DIR / f"fold{self.fold}_best.pth"
        self.checkpoint_path = resolve_project_output(checkpoint_path)

        self.configured_model_name = str(
            MODEL_CONFIGS["segformer"].get("model_name", "nvidia/mit-b0")
        )

        print(f"Device: {self.device} | Fold: {self.fold}")
        print(f"Checkpoint: {self.checkpoint_path}")
        print(f"Configured model: {self.configured_model_name}")

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {self.checkpoint_path}\n"
                "Check that the corresponding 5-fold CV checkpoint exists."
            )

        self.test_meta: Optional[pd.DataFrame] = None

    def _load_model(self) -> torch.nn.Module:
        """Load the exact fold checkpoint produced by train_segformer_ddp_final.py."""
        try:
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            # Compatibility with PyTorch versions without the weights_only argument.
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu")

        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise KeyError(
                "The corrected CV trainer saves a checkpoint dictionary with a 'model' "
                f"state-dict entry. Invalid checkpoint: {self.checkpoint_path}"
            )

        # Reject legacy or mismatched checkpoints rather than silently evaluating
        # a model trained with another objective, fold, or architecture.
        objective = checkpoint.get("training_objective")
        if objective != "pixelwise_cross_entropy":
            raise ValueError(
                f"Fold {self.fold}: expected training_objective='pixelwise_cross_entropy', "
                f"found {objective!r}. This may be a legacy/incompatible checkpoint."
            )
        num_labels = int(checkpoint.get("num_labels", -1))
        if num_labels != 2:
            raise ValueError(
                f"Fold {self.fold}: expected a two-class checkpoint, found num_labels={num_labels}."
            )
        checkpoint_fold = checkpoint.get("fold")
        if checkpoint_fold is None or int(checkpoint_fold) != self.fold:
            raise ValueError(
                f"Checkpoint fold mismatch: evaluator requested fold {self.fold}, "
                f"checkpoint records fold {checkpoint_fold!r}."
            )
        checkpoint_model_name = checkpoint.get("model_name")
        if not checkpoint_model_name:
            raise KeyError("Checkpoint is missing the 'model_name' metadata field.")
        if str(checkpoint_model_name) != self.configured_model_name:
            raise ValueError(
                "Model architecture mismatch between configs and checkpoint: "
                f"configs={self.configured_model_name!r}, "
                f"checkpoint={checkpoint_model_name!r}."
            )

        if checkpoint.get("checkpoint_selection") != "lowest_sample_weighted_validation_loss":
            raise ValueError(
                "Checkpoint was not marked as selected by the current trainer's "
                "lowest sample-weighted validation loss protocol."
            )

        self.model_name = str(checkpoint_model_name)
        # The trained checkpoint contains the complete model weights. Load only
        # the architecture config from the local Hugging Face cache to avoid
        # unnecessary weight downloads before restoring the trained state_dict.
        try:
            model_config = SegformerConfig.from_pretrained(
                self.model_name,
                local_files_only=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not load the cached SegFormer config for {self.model_name!r}. "
                "The config must already be cached because this model was used for training."
            ) from exc
        model_config.num_labels = 2
        model_config.id2label = {0: "background", 1: "corrosion"}
        model_config.label2id = {"background": 0, "corrosion": 1}
        model = SegformerForSemanticSegmentation(model_config)
        if int(model.config.num_labels) != 2:
            raise RuntimeError(
                f"Expected model.config.num_labels=2, got {model.config.num_labels}."
            )

        state_dict = checkpoint["model"]
        if not isinstance(state_dict, dict):
            raise TypeError("Checkpoint['model'] must be a state-dict dictionary.")
        # The trainer saves model.module.state_dict(), so keys must not have a
        # DistributedDataParallel 'module.' prefix. Strict loading catches any
        # architectural/state-dict mismatch instead of partially loading weights.
        if state_dict and all(str(key).startswith("module.") for key in state_dict):
            raise ValueError(
                "Checkpoint state_dict has a 'module.' prefix, unlike the current "
                "trainer output. Refusing an ambiguous checkpoint format."
            )
        model.load_state_dict(state_dict, strict=True)
        model.to(self.device)
        model.eval()

        checkpoint_epoch = checkpoint.get("epoch")
        if checkpoint_epoch is not None:
            # The trainer stores one-based epoch_number, so do NOT add one here.
            print(f"Selected checkpoint epoch: {int(checkpoint_epoch)}")
        if checkpoint.get("best_val_loss") is not None:
            print(f"Best validation loss: {float(checkpoint['best_val_loss']):.6f}")
        if checkpoint.get("val_dice_at_best_loss") is not None:
            print(
                "Validation Dice at selected checkpoint: "
                f"{float(checkpoint['val_dice_at_best_loss']):.4f}"
            )
        if checkpoint.get("best_val_dice_observed") is not None:
            print(
                "Best validation Dice observed (monitor only): "
                f"{float(checkpoint['best_val_dice_observed']):.4f} "
                f"at epoch {checkpoint.get('best_epoch_by_dice_observed')}"
            )
        print(
            "Checkpoint metadata verified: "
            f"fold={self.fold}, objective={objective}, num_labels={num_labels}, "
            f"model={self.model_name}"
        )
        return model

    @staticmethod
    def _basename(value: Any) -> str:
        return str(value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()

    def _get_test_data(self) -> Optional[DataLoader]:
        """Create test loader in the exact specimen order declared by the CV JSON.

        The original evaluator filtered metadata by a set-like membership test.
        That was sufficient for aggregate metrics, but not safe for associating
        predictions with image IDs in a per-image CSV. Here, metadata is reindexed
        to the explicit test specimen order stored in the split JSON.
        """
        test_section = self.fold_data.get("test")
        if not isinstance(test_section, dict) or "specimens" not in test_section:
            raise KeyError(f"Fold {self.fold}: test section is missing 'specimens'.")

        test_specimens = [str(x).strip() for x in test_section["specimens"]]
        if not test_specimens:
            print(f"Fold {self.fold}: test split is empty.")
            return None
        if len(test_specimens) != len(set(test_specimens)):
            raise ValueError(f"Fold {self.fold}: duplicate IDs in test/specimens.")

        metadata_ids = set(self.metadata["specimen_id"])
        missing_ids = [x for x in test_specimens if x not in metadata_ids]
        if missing_ids:
            raise ValueError(
                f"Fold {self.fold}: {len(missing_ids)} test specimen IDs are absent from metadata: "
                f"{missing_ids[:10]}"
            )

        metadata_indexed = self.metadata.set_index("specimen_id", drop=False)
        test_meta = metadata_indexed.loc[test_specimens].reset_index(drop=True)

        # When image/mask paths are present in the split JSON, check that the
        # metadata rows selected above correspond to the same ordered samples.
        for split_key, metadata_key in (("images", "image_path"), ("masks", "mask_path")):
            split_values = test_section.get(split_key)
            if split_values is not None:
                if len(split_values) != len(test_meta):
                    raise ValueError(
                        f"Fold {self.fold}: test/{split_key} has {len(split_values)} entries, "
                        f"but test/specimens has {len(test_meta)}."
                    )
                for specimen_id, split_path, metadata_path in zip(
                    test_specimens, split_values, test_meta[metadata_key].tolist()
                ):
                    if self._basename(split_path) != self._basename(metadata_path):
                        raise ValueError(
                            f"Fold {self.fold}: {split_key} path mismatch for {specimen_id}: "
                            f"split={split_path!r}, metadata={metadata_path!r}"
                        )

        self.test_meta = test_meta
        print(
            f"Test specimens/images: {len(test_specimens)} | "
            f"metadata rows aligned in split order: {len(test_meta)}"
        )

        val_transform = get_val_transform()
        test_dataset = CorrosionDataset(
            test_meta["image_path"].tolist(),
            test_meta["mask_path"].tolist(),
            transform=val_transform,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )
        return test_loader

    @staticmethod
    def _calculate_mask_coverage(
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, Any]:
        """Calculate mask-derived coverage and diagnostics for one image.

        Coverage is the percentage of foreground pixels in the evaluated mask.
        The error is expressed in percentage points (pp), not relative percent.
        """
        prediction = prediction.to(dtype=torch.long)
        target = target.to(dtype=torch.long)

        target_values = torch.unique(target)
        if not torch.all((target_values == 0) | (target_values == 1)):
            raise ValueError(
                "Ground-truth masks must contain binary labels 0/1; "
                f"found {target_values.tolist()}"
            )

        pred_mask = prediction == 1
        target_mask = target == 1

        pred_count = int(pred_mask.sum().item())
        target_count = int(target_mask.sum().item())
        total_pixels = int(target.numel())
        if total_pixels <= 0:
            raise ValueError("Encountered an empty mask tensor with zero pixels.")

        intersection = int((pred_mask & target_mask).sum().item())
        false_positive_pixels = int((pred_mask & ~target_mask).sum().item())
        false_negative_pixels = int((~pred_mask & target_mask).sum().item())

        pred_coverage_pct = 100.0 * pred_count / total_pixels
        gt_coverage_pct = 100.0 * target_count / total_pixels
        coverage_error_pp = pred_coverage_pct - gt_coverage_pct
        image_type = "corrosion" if target_count > 0 else "background_only"

        return {
            "image_type": image_type,
            "gt_coverage_pct": float(gt_coverage_pct),
            "pred_coverage_pct": float(pred_coverage_pct),
            "coverage_error_pp": float(coverage_error_pp),
            "absolute_coverage_error_pp": float(abs(coverage_error_pp)),
            "ground_truth_corrosion_pixels": target_count,
            "predicted_corrosion_pixels": pred_count,
            "intersection_pixels": intersection,
            "false_positive_pixels": false_positive_pixels,
            "false_negative_pixels": false_negative_pixels,
            "clean_image_false_positive": bool(target_count == 0 and pred_count > 0),
        }

    def evaluate(self) -> Tuple[Optional[Dict[str, Any]], Optional[pd.DataFrame]]:
        model = self._load_model()
        test_loader = self._get_test_data()
        if test_loader is None or self.test_meta is None:
            return None, None

        records: List[Dict[str, Any]] = []
        sample_offset = 0

        with torch.inference_mode():
            for images, masks in tqdm(test_loader, desc=f"Evaluating SegFormer fold {self.fold}"):
                images = images.to(self.device, non_blocking=True)

                if masks.ndim == 4 and masks.shape[1] == 1:
                    masks = masks[:, 0]
                if masks.ndim != 3:
                    raise ValueError(
                        f"Expected masks with shape (B,H,W), got {tuple(masks.shape)}"
                    )
                masks = masks.to(self.device, dtype=torch.long, non_blocking=True)

                outputs = model(pixel_values=images)
                logits = outputs.logits
                if logits.shape[-2:] != masks.shape[-2:]:
                    logits = nn.functional.interpolate(
                        logits,
                        size=masks.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )

                predictions = torch.argmax(logits, dim=1)

                for batch_index, (prediction, target) in enumerate(zip(predictions, masks)):
                    row_index = sample_offset + batch_index
                    if row_index >= len(self.test_meta):
                        raise RuntimeError(
                            f"Fold {self.fold}: DataLoader produced more samples than metadata rows."
                        )

                    metadata_row = self.test_meta.iloc[row_index]
                    specimen_id = str(metadata_row["specimen_id"])
                    target_count = int((target == 1).sum().item())

                    # Call the project's original metric function on one image
                    # to preserve its exact Dice/IoU/Precision/Recall definitions.
                    image_metrics = compute_metrics(
                        logits[batch_index : batch_index + 1],
                        target.unsqueeze(0),
                    )

                    coverage_metrics = self._calculate_mask_coverage(prediction, target)

                    record: Dict[str, Any] = {
                        "fold": self.fold,
                        "specimen_id": specimen_id,
                        "coating": specimen_id.split("-", 1)[0],
                        "image_path": str(metadata_row["image_path"]),
                        "mask_path": str(metadata_row["mask_path"]),
                        **coverage_metrics,
                        "pixel_accuracy": float(image_metrics["pixel_accuracy"]),
                        "dice": float(image_metrics["mean_dice"]) if target_count > 0 else np.nan,
                        "iou": float(image_metrics["mean_iou"]) if target_count > 0 else np.nan,
                        "precision": float(image_metrics["mean_precision"]) if target_count > 0 else np.nan,
                        "recall": float(image_metrics["mean_recall"]) if target_count > 0 else np.nan,
                    }
                    records.append(record)

                sample_offset += len(images)

        if len(records) != len(self.test_meta):
            raise RuntimeError(
                f"Fold {self.fold}: evaluated {len(records)} images, "
                f"but metadata contains {len(self.test_meta)} test images."
            )

        per_image = pd.DataFrame(records)
        corrosion = per_image[per_image["image_type"] == "corrosion"]
        background = per_image[per_image["image_type"] == "background_only"]

        if corrosion.empty:
            raise RuntimeError(f"Fold {self.fold}: no corrosion-containing test images were found.")

        observed_counts = {
            "total": int(len(per_image)),
            "corrosion": int(len(corrosion)),
            "background_only": int(len(background)),
        }
        expected_counts = EXPECTED_FOLD_COUNTS[self.fold]
        if observed_counts != expected_counts:
            raise RuntimeError(
                f"Fold {self.fold}: expected image counts {expected_counts}, "
                f"observed {observed_counts}. Check the CV split JSON and GT masks."
            )

        # Keep the metric populations explicit: foreground overlap is defined
        # only on corrosion images; coverage error includes every test image.
        result: Dict[str, Any] = {
            "fold": self.fold,
            "n_total": observed_counts["total"],
            "n_corroded": observed_counts["corrosion"],
            "n_background": observed_counts["background_only"],
            "dice_corroded_image_mean": float(corrosion["dice"].mean()),
            "iou_corroded_image_mean": float(corrosion["iou"].mean()),
            "precision_corroded_image_mean": float(corrosion["precision"].mean()),
            "recall_corroded_image_mean": float(corrosion["recall"].mean()),
            "coverage_mae_all_image_mean_pp": float(
                per_image["absolute_coverage_error_pp"].mean()
            ),
            "coverage_bias_all_image_mean_pp": float(
                per_image["coverage_error_pp"].mean()
            ),
        }

        print(f"\n{'=' * 68}")
        print(f"SegFormer – Fold {self.fold} [5-FOLD CV]")
        print(f"{'=' * 68}")
        print(
            f"Images: {result['n_total']} total | {result['n_corroded']} corrosion | "
            f"{result['n_background']} background-only"
        )
        for metric in ("dice", "iou", "precision", "recall"):
            print(
                f"{metric.capitalize():<12}: "
                f"{result[f'{metric}_corroded_image_mean'] * 100.0:.2f}% "
                "(corrosion images)"
            )
        print(f"Coverage MAE : {result['coverage_mae_all_image_mean_pp']:.4f} pp (all images)")
        print(f"Coverage bias: {result['coverage_bias_all_image_mean_pp']:+.4f} pp (all images)")

        return result, per_image


def _mean_and_sample_sd(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
    clean = np.asarray([float(x) for x in values if x is not None and np.isfinite(float(x))], dtype=float)
    if clean.size == 0:
        return None, None
    mean = float(clean.mean())
    sd = float(clean.std(ddof=1)) if clean.size > 1 else 0.0
    return mean, sd


def build_overall_summary(
    fold_results: List[Dict[str, Any]],
    all_per_image: pd.DataFrame,
    missing_folds: List[int],
) -> Dict[str, Any]:
    """Build macro-fold and image-wise means with explicit metric populations."""
    corrosion = all_per_image[all_per_image["image_type"] == "corrosion"]
    background = all_per_image[all_per_image["image_type"] == "background_only"]
    complete = len(fold_results) == N_EXPECTED_FOLDS and not missing_folds

    overall: Dict[str, Any] = {
        "n_folds_expected": N_EXPECTED_FOLDS,
        "n_folds_evaluated": int(len(fold_results)),
        "complete_5fold_cv": bool(complete),
        "missing_folds": list(missing_folds),
        "n_total": int(len(all_per_image)),
        "n_corroded": int(len(corrosion)),
        "n_background": int(len(background)),
    }

    for metric in ("dice", "iou", "precision", "recall"):
        fold_values = [r[f"{metric}_corroded_image_mean"] for r in fold_results]
        fold_mean, fold_sd = _mean_and_sample_sd(fold_values)
        overall[f"{metric}_macro_fold_mean_pct"] = (
            fold_mean * 100.0 if fold_mean is not None else None
        )
        overall[f"{metric}_macro_fold_sd_pct"] = (
            fold_sd * 100.0 if fold_sd is not None else None
        )
        overall[f"{metric}_imagewise_mean_corroded_pct"] = (
            float(corrosion[metric].mean() * 100.0) if not corrosion.empty else None
        )

    for source_key, prefix in (
        ("coverage_mae_all_image_mean_pp", "coverage_mae"),
        ("coverage_bias_all_image_mean_pp", "coverage_bias"),
    ):
        fold_mean, fold_sd = _mean_and_sample_sd([r[source_key] for r in fold_results])
        overall[f"{prefix}_macro_fold_mean_pp"] = fold_mean
        overall[f"{prefix}_macro_fold_sd_pp"] = fold_sd

    # Image-wise coverage values are calculated over all evaluated images,
    # including the background-only negative controls.
    overall["coverage_mae_imagewise_mean_all_images_pp"] = (
        float(all_per_image["absolute_coverage_error_pp"].mean())
        if not all_per_image.empty else None
    )
    overall["coverage_bias_imagewise_mean_all_images_pp"] = (
        float(all_per_image["coverage_error_pp"].mean())
        if not all_per_image.empty else None
    )
    return overall


def save_fold_outputs(
    output_dir: Path,
    fold: int,
    result: Dict[str, Any],
    per_image: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = output_dir / f"fold{fold}_eval_per_image.csv"
    summary_path = output_dir / f"fold{fold}_eval_summary.json"
    per_image.to_csv(per_image_path, index=False)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"Per-image CSV saved: {per_image_path}")
    print(f"Fold summary JSON saved: {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate SegFormer 5-fold CV checkpoints produced by "
            "train_segformer_ddp_final.py."
        )
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(DEFAULT_CHECKPOINT_DIR),
        help=(
            "Directory containing fold1_best.pth ... fold5_best.pth. "
            "Must match the trainer --output-dir."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_EVALUATION_DIR),
        help="Directory for evaluation CSV/JSON outputs (separate from checkpoints).",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        choices=range(1, N_EXPECTED_FOLDS + 1),
        default=list(range(1, N_EXPECTED_FOLDS + 1)),
        help="Folds to evaluate; default evaluates all five folds.",
    )
    return parser.parse_args()


def validate_run_config(checkpoint_dir: Path) -> None:
    """Cross-check the trainer's run_config when it is available."""
    run_config_path = checkpoint_dir / "run_config.json"
    if not run_config_path.is_file():
        print(
            "Warning: run_config.json was not found beside the checkpoints. "
            "Checkpoint-level metadata will still be validated."
        )
        return

    with run_config_path.open("r", encoding="utf-8") as handle:
        run_config = json.load(handle)
    training_config = run_config.get("training_config", {})
    recorded_model = training_config.get("model_name")
    configured_model = str(MODEL_CONFIGS["segformer"].get("model_name", "nvidia/mit-b0"))
    if recorded_model and str(recorded_model) != configured_model:
        raise ValueError(
            "run_config.json model_name does not match current configs.MODEL_CONFIGS: "
            f"run_config={recorded_model!r}, configs={configured_model!r}."
        )
    recorded_split = run_config.get("cv_splits_path")
    if recorded_split:
        current_split = resolve_project_file(CV_SPLITS_PATH, "CV split JSON")
        if Path(recorded_split).resolve() != current_split.resolve():
            raise ValueError(
                "The checkpoint directory run_config.json references a different CV split file: "
                f"{recorded_split!r}; current configs.CV_SPLITS_PATH resolves to "
                f"{str(current_split)!r}."
            )


def main() -> None:
    args = parse_args()
    if len(args.folds) != len(set(args.folds)):
        raise ValueError("Duplicate fold numbers were supplied.")

    checkpoint_dir = resolve_project_output(args.checkpoint_dir)
    output_root = resolve_project_output(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    validate_run_config(checkpoint_dir)

    # Fail before inference if any requested checkpoint is absent. This avoids
    # accidentally reporting a partial CV result as the full five-fold result.
    checkpoint_paths = {fold: checkpoint_dir / f"fold{fold}_best.pth" for fold in args.folds}
    missing_paths = [path for path in checkpoint_paths.values() if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Missing corrected SegFormer CV checkpoint(s). Expected the outputs of "
            "train_segformer_ddp_final.py in: " + str(checkpoint_dir) + "\n" +
            "Missing: " + ", ".join(str(path) for path in missing_paths) + "\n" +
            "Do not substitute the legacy SAVE_DIR/segformer checkpoints."
        )

    fold_results: List[Dict[str, Any]] = []
    per_image_frames: List[pd.DataFrame] = []
    missing_folds = sorted(set(range(1, N_EXPECTED_FOLDS + 1)) - set(args.folds))

    print("\nSegFormer CV evaluation preflight passed.")
    print(f"Project root: {BASE_DIR}")
    print(f"CV split JSON: {resolve_project_file(CV_SPLITS_PATH, 'CV split JSON')}")
    print(f"Metadata: {resolve_project_file(METADATA_PATH, 'metadata CSV')}")
    print(f"Checkpoint directory: {checkpoint_dir}")
    print(f"Evaluation output directory: {output_root}")
    print(f"Folds requested: {args.folds}")

    for fold in args.folds:
        evaluator = SegFormerEvaluator(
            fold=fold,
            checkpoint_path=checkpoint_paths[fold],
        )
        result, per_image = evaluator.evaluate()
        if result is None or per_image is None:
            raise RuntimeError(f"Fold {fold}: evaluator returned no results.")
        fold_results.append(result)
        per_image_frames.append(per_image)
        save_fold_outputs(output_root, fold, result, per_image)

    if not per_image_frames:
        raise RuntimeError("No fold predictions were evaluated.")
    all_per_image = pd.concat(per_image_frames, ignore_index=True)

    # Each evaluated image must occur once, and no physical specimen may be
    # tested by multiple folds. The full five-fold run must cover all 526 images.
    duplicated_ids = all_per_image.loc[
        all_per_image["specimen_id"].duplicated(keep=False), "specimen_id"
    ].tolist()
    if duplicated_ids:
        raise RuntimeError(
            "The evaluated CV test folds contain duplicate specimen_id values: "
            f"{duplicated_ids[:10]}"
        )

    overall = build_overall_summary(fold_results, all_per_image, missing_folds)
    if overall["complete_5fold_cv"]:
        observed = {
            "total": overall["n_total"],
            "corrosion": overall["n_corroded"],
            "background_only": overall["n_background"],
        }
        if observed != EXPECTED_FULL_CV_COUNTS:
            raise RuntimeError(
                "The completed 5-fold CV evaluation does not match the established "
                f"Paper 1 image counts. Expected {EXPECTED_FULL_CV_COUNTS}, observed {observed}."
            )

    all_per_image_path = output_root / "eval_per_image_all_folds.csv"
    fold_summary_path = output_root / "eval_fold_summary.csv"
    summary_path = output_root / "eval_summary.json"
    all_per_image.to_csv(all_per_image_path, index=False)
    pd.DataFrame(fold_results).to_csv(fold_summary_path, index=False)

    complete_summary = {
        "checkpoint_dir": str(checkpoint_dir),
        "evaluation_output_dir": str(output_root),
        "evaluated_folds": list(args.folds),
        "overall": overall,
        "fold_results": fold_results,
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(complete_summary, f, indent=2, ensure_ascii=False, allow_nan=False)

    # Save the legacy list-shaped result in the new evaluation directory only;
    # never overwrite results from the earlier SegFormer training run.
    legacy_results_path = output_root / "results_segmentation.json"
    with legacy_results_path.open("w", encoding="utf-8") as f:
        json.dump(fold_results, f, indent=2, ensure_ascii=False, allow_nan=False)

    print("\n" + "=" * 76)
    print("SegFormer – 5-FOLD CV SUMMARY")
    print("=" * 76)
    print(
        f"Folds evaluated: {overall['n_folds_evaluated']}/{N_EXPECTED_FOLDS} | "
        f"Complete: {overall['complete_5fold_cv']}"
    )
    if missing_folds:
        print(f"Missing folds: {missing_folds}")
    print(
        f"Images: {overall['n_total']} total | {overall['n_corroded']} corrosion | "
        f"{overall['n_background']} background-only"
    )

    print("\nMacro-fold mean ± sample SD (%), overlap metrics on corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        mean_value = overall[f"{metric}_macro_fold_mean_pct"]
        sd_value = overall[f"{metric}_macro_fold_sd_pct"]
        if mean_value is not None:
            print(f"  {metric.capitalize():<10}: {mean_value:.2f} ± {sd_value:.2f}%")

    print("\nImage-wise mean (%), overlap metrics on corrosion images:")
    for metric in ("dice", "iou", "precision", "recall"):
        value = overall[f"{metric}_imagewise_mean_corroded_pct"]
        if value is not None:
            print(f"  {metric.capitalize():<10}: {value:.2f}%")

    print("\nCoverage metrics (all test images, including background-only):")
    print(
        f"  MAE macro-fold mean ± SD: {overall['coverage_mae_macro_fold_mean_pp']:.4f} ± "
        f"{overall['coverage_mae_macro_fold_sd_pp']:.4f} pp"
    )
    print(
        f"  MAE image-wise mean: {overall['coverage_mae_imagewise_mean_all_images_pp']:.4f} pp"
    )
    print(
        f"  Bias macro-fold mean ± SD: {overall['coverage_bias_macro_fold_mean_pp']:+.4f} ± "
        f"{overall['coverage_bias_macro_fold_sd_pp']:.4f} pp"
    )
    print(
        f"  Bias image-wise mean: {overall['coverage_bias_imagewise_mean_all_images_pp']:+.4f} pp"
    )

    print("\nSaved outputs:")
    print(f"  Per-image CSV:       {all_per_image_path}")
    print(f"  Fold summary CSV:    {fold_summary_path}")
    print(f"  Overall summary:     {summary_path}")
    print(f"  Fold result JSON:    {legacy_results_path}")


if __name__ == "__main__":
    main()
