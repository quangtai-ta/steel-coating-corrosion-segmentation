"""
Generate five-fold out-of-fold predictions for UNet++.
Each image is predicted only by the checkpoint belonging to its held-out fold.
Saves RGB overlays and 0/255 binary masks, with strict coverage/audit checks.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def find_project_root():
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        has_config = (candidate / "configs.py").is_file() or (candidate / "configs").is_dir()
        if (candidate / "shared_utils").is_dir() and has_config:
            return candidate
    return here


BASE_DIR = find_project_root()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from configs import CV_SPLITS_PATH, METADATA_PATH
from predict_unetplusplus_checked import UNetPlusPlusPredictor

EXPECTED_FOLD_IMAGE_COUNTS = [114, 107, 95, 114, 96]
EXPECTED_TOTAL_IMAGES = 526


def resolve_config_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = BASE_DIR / path
    if not path.is_file():
        raise FileNotFoundError(f"Required project file not found: {path}")
    return path


def load_splits_and_metadata():
    split_path = resolve_config_path(CV_SPLITS_PATH)
    metadata_path = resolve_config_path(METADATA_PATH)
    with split_path.open("r", encoding="utf-8") as f:
        folds = json.load(f)
    metadata = pd.read_csv(metadata_path)

    required = {"specimen_id", "image_path"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata is missing columns: {sorted(missing)}")
    if len(metadata) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_IMAGES} metadata rows, found {len(metadata)}"
        )
    if metadata["specimen_id"].astype(str).duplicated().any():
        raise ValueError("metadata contains duplicate specimen_id values")
    if not isinstance(folds, list) or len(folds) != 5:
        raise ValueError(f"Expected exactly 5 CV folds, found {len(folds)}")
    return folds, metadata


def main():
    print("=" * 68)
    print("UNet++ - Five-fold out-of-fold prediction")
    print("=" * 68)

    folds, metadata = load_splits_and_metadata()
    output_base = Path("./predictions_unetpp_cv_checked_final")
    output_base.mkdir(parents=True, exist_ok=True)

    all_predicted_ids = []
    expected_ids = set(metadata["specimen_id"].astype(str))

    for fold_idx, fold_data in enumerate(folds):
        fold_num = fold_idx + 1
        test_specimens = [str(x) for x in fold_data["test"]["specimens"]]
        # Keep the exact ordering declared by the split JSON.
        indexed = metadata.assign(
            specimen_id=metadata["specimen_id"].astype(str)
        ).set_index("specimen_id", drop=False)
        missing_specimens = [sid for sid in test_specimens if sid not in indexed.index]
        if missing_specimens:
            raise ValueError(
                f"Fold {fold_num}: test specimen IDs missing from metadata: "
                f"{missing_specimens[:8]}"
            )
        test_meta = indexed.loc[test_specimens].reset_index(drop=True)

        expected_count = EXPECTED_FOLD_IMAGE_COUNTS[fold_idx]
        if len(test_meta) != expected_count:
            raise ValueError(
                f"Fold {fold_num}: expected {expected_count} test images, "
                f"found {len(test_meta)}"
            )
        if test_meta["specimen_id"].duplicated().any():
            raise ValueError(f"Fold {fold_num}: duplicate test specimen IDs")

        fold_dir = output_base / f"fold{fold_num}"
        img_out_dir = fold_dir / "images"
        mask_out_dir = fold_dir / "masks"
        img_out_dir.mkdir(parents=True, exist_ok=True)
        mask_out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nFold {fold_num}: {len(test_meta)} test images")
        predictor = UNetPlusPlusPredictor(fold=fold_num)

        fold_ids = test_meta["specimen_id"].astype(str).tolist()
        for row in test_meta.itertuples(index=False):
            image_rel = row.image_path
            image_name = Path(str(image_rel)).name
            overlay_path = img_out_dir / image_name
            mask_path = mask_out_dir / image_name

            predicted_mask = predictor.predict_single(
                image_rel, save_path=str(overlay_path), return_mask=True
            )
            if predicted_mask is None:
                raise RuntimeError(
                    f"Fold {fold_num}: predictor returned no mask for {image_rel}"
                )
            predicted_mask = np.asarray(predicted_mask)
            if predicted_mask.ndim != 2:
                raise ValueError(
                    f"Expected 2D mask for {image_rel}, got shape {predicted_mask.shape}"
                )
            unique_values = set(
                int(value) for value in np.unique(predicted_mask.reshape(-1))
            )
            if not unique_values.issubset({0, 255}):
                raise ValueError(
                    f"Non-binary mask for {image_rel}: {sorted(unique_values)}"
                )
            if not cv2.imwrite(str(mask_path), predicted_mask.astype(np.uint8)):
                raise OSError(f"Failed to save predicted mask: {mask_path}")

        all_predicted_ids.extend(fold_ids)
        print(
            f"Fold {fold_num} complete: {len(test_meta)} masks and overlays saved "
            f"under {fold_dir}"
        )

        del predictor

    predicted_set = set(all_predicted_ids)
    duplicates = len(all_predicted_ids) - len(predicted_set)
    missing = expected_ids - predicted_set
    unexpected = predicted_set - expected_ids
    if duplicates or missing or unexpected or len(all_predicted_ids) != EXPECTED_TOTAL_IMAGES:
        raise RuntimeError(
            "OOF audit failed: "
            f"predicted_rows={len(all_predicted_ids)}, unique={len(predicted_set)}, "
            f"duplicates={duplicates}, missing={len(missing)}, unexpected={len(unexpected)}"
        )

    print("\nOOF audit passed.")
    print(f"Total predictions: {len(all_predicted_ids)} unique images.")
    print(f"Output directory: {output_base.resolve()}")


if __name__ == "__main__":
    main()
