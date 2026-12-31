"""
Generate out-of-fold SegFormer predictions for the five-fold specimen-level CV.

Each image is predicted exactly once by the checkpoint belonging to the fold
for which its specimen was held out. Saves overlays and binary masks separately
and writes a complete prediction audit.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from configs import CV_SPLITS_PATH, METADATA_PATH
from predict_segformer_checked import SegFormerPredictor


EXPECTED_FOLD_IMAGE_COUNTS = [114, 107, 95, 114, 96]
EXPECTED_TOTAL_IMAGES = 526


def resolve_input_path(value, description):
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [
        path,
        BASE_DIR / path,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not find {description}. Tried: "
        + ", ".join(str(p) for p in candidates)
    )


def main():
    split_path = resolve_input_path(CV_SPLITS_PATH, "CV split JSON")
    metadata_path = resolve_input_path(METADATA_PATH, "metadata CSV")

    with split_path.open("r", encoding="utf-8") as handle:
        cv_splits = json.load(handle)
    metadata = pd.read_csv(metadata_path)

    required_columns = {"specimen_id", "image_path"}
    missing_columns = required_columns - set(metadata.columns)
    if missing_columns:
        raise KeyError(f"Metadata is missing columns: {sorted(missing_columns)}")

    if len(cv_splits) != 5:
        raise ValueError(f"Expected 5 CV folds, found {len(cv_splits)}.")

    if metadata["image_path"].isna().any():
        raise ValueError("Metadata contains empty image_path entries.")
    if metadata["image_path"].duplicated().any():
        duplicated = metadata.loc[
            metadata["image_path"].duplicated(keep=False), "image_path"
        ].tolist()
        raise ValueError(f"Duplicate metadata image_path values: {duplicated[:10]}")

    output_base = Path("./predictions_segformer_oof_checked")
    output_base.mkdir(parents=True, exist_ok=True)

    all_expected_paths = []
    all_predicted_paths = []
    fold_audit = []
    failures = []

    print("=" * 72)
    print("SegFormer corrected five-fold CV: out-of-fold prediction")
    print(f"CV split file: {split_path}")
    print(f"Metadata file: {metadata_path}")
    print(f"Output directory: {output_base.resolve()}")
    print("=" * 72)

    for fold_index, split in enumerate(cv_splits, start=1):
        test_specimens = split["test"]["specimens"]
        test_meta = metadata[
            metadata["specimen_id"].isin(test_specimens)
        ].copy()

        expected_count = EXPECTED_FOLD_IMAGE_COUNTS[fold_index - 1]
        if len(test_meta) != expected_count:
            raise RuntimeError(
                f"Fold {fold_index}: expected {expected_count} test images "
                f"from the established CV split, found {len(test_meta)}."
            )

        if test_meta["image_path"].duplicated().any():
            raise RuntimeError(f"Fold {fold_index} has duplicate image paths.")

        fold_dir = output_base / f"fold{fold_index}"
        image_output_dir = fold_dir / "images"
        mask_output_dir = fold_dir / "masks"
        image_output_dir.mkdir(parents=True, exist_ok=True)
        mask_output_dir.mkdir(parents=True, exist_ok=True)

        predictor = SegFormerPredictor(fold=fold_index)
        fold_expected = test_meta["image_path"].astype(str).tolist()
        fold_predicted = []

        print(
            f"\nFold {fold_index}: {len(test_meta)} images, "
            f"{len(test_specimens)} held-out specimens"
        )

        for _, row in test_meta.iterrows():
            image_rel = str(row["image_path"])
            image_name = Path(image_rel).name
            overlay_path = image_output_dir / image_name
            mask_path = mask_output_dir / image_name

            try:
                pred_mask = predictor.predict_single(
                    image_rel,
                    save_path=str(overlay_path),
                    return_mask=True,
                )
                if pred_mask is None:
                    raise RuntimeError("predict_single returned no mask.")

                pred_mask = np.asarray(pred_mask)
                if pred_mask.ndim != 2:
                    raise ValueError(
                        f"Expected a 2D mask, received shape {pred_mask.shape}."
                    )

                unique_values = set(np.unique(pred_mask).tolist())
                if not unique_values.issubset({0, 1, 255}):
                    raise ValueError(
                        f"Unexpected mask values: {sorted(unique_values)}"
                    )

                mask_to_save = (pred_mask > 0).astype(np.uint8) * 255
                if not cv2.imwrite(str(mask_path), mask_to_save):
                    raise IOError(f"Failed to save binary mask: {mask_path}")

                fold_predicted.append(image_rel)
                all_predicted_paths.append(image_rel)

            except Exception as exc:
                failures.append(
                    {
                        "fold": fold_index,
                        "image_path": image_rel,
                        "error": repr(exc),
                    }
                )
                print(f"ERROR [{image_rel}]: {exc}")

        fold_audit.append(
            {
                "fold": fold_index,
                "held_out_specimens": list(test_specimens),
                "expected_images": len(fold_expected),
                "predicted_images": len(fold_predicted),
                "failed_images": len(fold_expected) - len(fold_predicted),
                "output_directory": str(fold_dir.resolve()),
            }
        )
        all_expected_paths.extend(fold_expected)
        print(
            f"Fold {fold_index} complete: "
            f"{len(fold_predicted)}/{len(fold_expected)} predictions saved."
        )

        del predictor

    expected_set = set(all_expected_paths)
    predicted_set = set(all_predicted_paths)
    missing_paths = sorted(expected_set - predicted_set)
    unexpected_paths = sorted(predicted_set - expected_set)

    duplicate_predictions = sorted(
        path for path in predicted_set
        if all_predicted_paths.count(path) > 1
    )

    from predict_segformer_checked import _default_checkpoint_dir

    audit = {
        "model": "SegFormer",
        "protocol": "five-fold specimen-level cross-validation",
        "checkpoint_directory": str(_default_checkpoint_dir()),
        "expected_total_images": len(expected_set),
        "predicted_total_images": len(all_predicted_paths),
        "expected_fold_image_counts": EXPECTED_FOLD_IMAGE_COUNTS,
        "folds": fold_audit,
        "missing_image_paths": missing_paths,
        "unexpected_image_paths": unexpected_paths,
        "duplicate_predictions": duplicate_predictions,
        "failures": failures,
        "complete": (
            len(expected_set) == EXPECTED_TOTAL_IMAGES
            and len(all_predicted_paths) == EXPECTED_TOTAL_IMAGES
            and not missing_paths
            and not unexpected_paths
            and not duplicate_predictions
            and not failures
        ),
    }

    audit_path = output_base / "prediction_audit.json"
    with audit_path.open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print(f"Expected unique images: {len(expected_set)}")
    print(f"Predictions saved: {len(all_predicted_paths)}")
    print(f"Missing: {len(missing_paths)}")
    print(f"Unexpected: {len(unexpected_paths)}")
    print(f"Duplicate predictions: {len(duplicate_predictions)}")
    print(f"Failures: {len(failures)}")
    print(f"Audit: {audit_path.resolve()}")
    print(f"Complete: {audit['complete']}")
    print("=" * 72)

    if not audit["complete"]:
        raise RuntimeError(
            "SegFormer OOF prediction is incomplete. Inspect prediction_audit.json."
        )


if __name__ == "__main__":
    main()
