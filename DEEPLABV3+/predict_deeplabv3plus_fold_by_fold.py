"""Generate out-of-fold DeepLabV3+ predictions for all five CV test folds.

Loads each fold's best checkpoint from the checked-final training directory.
Saves RGB overlays and binary (0/255) masks in separate directories.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import pandas as pd


def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        has_config = (candidate / "configs.py").is_file() or (candidate / "configs").is_dir()
        if (candidate / "shared_utils").is_dir() and has_config:
            return candidate
    raise FileNotFoundError(
        "Could not locate project root (expected shared_utils/ and configs.py or configs/)."
    )


BASE_DIR = find_project_root()
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from configs import CV_SPLITS_PATH, METADATA_PATH  # noqa: E402
from predict_deeplabv3plus import DeepLabV3PlusPredictor  # noqa: E402

EXPECTED_FOLD_IMAGE_COUNTS = [114, 107, 95, 114, 96]
EXPECTED_TOTAL_IMAGES = 526
OUTPUT_BASE = Path("./predictions_deeplabv3+")

def resolve_config_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def main() -> None:
    split_path = resolve_config_path(CV_SPLITS_PATH)
    metadata_path = resolve_config_path(METADATA_PATH)
    if not split_path.is_file():
        raise FileNotFoundError(f"CV split JSON not found: {split_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")

    with split_path.open("r", encoding="utf-8") as file:
        cv_splits = json.load(file)
    if not isinstance(cv_splits, list) or len(cv_splits) != 5:
        raise ValueError(f"Expected exactly five folds in {split_path}")

    metadata = pd.read_csv(metadata_path)
    required_columns = {"specimen_id", "image_path"}
    missing = required_columns - set(metadata.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {sorted(missing)}")
    if len(metadata) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(f"Expected {EXPECTED_TOTAL_IMAGES} metadata rows, found {len(metadata)}")
    if metadata["specimen_id"].astype(str).duplicated().any():
        raise ValueError("Metadata contains duplicate specimen_id values")

    metadata = metadata.copy()
    metadata["specimen_id"] = metadata["specimen_id"].astype(str).str.strip()
    all_test_ids: list[str] = []
    # output_base = BASE_DIR / "predictions_deeplabv3plus"


    for fold_index, fold_data in enumerate(cv_splits, start=1):
        if "test" not in fold_data or "specimens" not in fold_data["test"]:
            raise KeyError(f"Fold {fold_index} is missing test.specimens")
        test_ids = [str(value).strip() for value in fold_data["test"]["specimens"]]
        if len(test_ids) != EXPECTED_FOLD_IMAGE_COUNTS[fold_index - 1]:
            raise ValueError(
                f"Fold {fold_index}: expected {EXPECTED_FOLD_IMAGE_COUNTS[fold_index - 1]} "
                f"test images, found {len(test_ids)}"
            )
        if len(test_ids) != len(set(test_ids)):
            raise ValueError(f"Fold {fold_index} test list contains duplicate specimen IDs")
        overlap = set(all_test_ids).intersection(test_ids)
        if overlap:
            raise ValueError(f"Fold {fold_index} test IDs overlap earlier folds: {sorted(overlap)[:5]}")

        indexed = metadata.set_index("specimen_id", drop=False)
        missing_ids = [value for value in test_ids if value not in indexed.index]
        if missing_ids:
            raise ValueError(f"Fold {fold_index}: test IDs absent from metadata: {missing_ids[:8]}")
        # Preserve the exact order declared in the split JSON.
        test_meta = indexed.loc[test_ids].reset_index(drop=True)

        fold_dir = OUTPUT_BASE / f"fold{fold_index}"
        overlay_dir = fold_dir / "images"
        mask_dir = fold_dir / "masks"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nFold {fold_index}: {len(test_meta)} test images")
        predictor = DeepLabV3PlusPredictor(fold=fold_index)
        fold_success = 0
        for _, row in test_meta.iterrows():
            image_rel = str(row["image_path"])
            image_name = Path(image_rel).name
            overlay_path = overlay_dir / image_name
            mask_path = mask_dir / image_name

            # Fail fast rather than silently producing an incomplete OOF set.
            predicted_mask = predictor.predict_single(image_rel, save_path=overlay_path)
            if predicted_mask is None:
                raise RuntimeError(f"Prediction returned no mask for {image_rel}")
            if predicted_mask.ndim != 2:
                raise ValueError(f"Expected a 2-D binary mask for {image_rel}, got {predicted_mask.shape}")
            # predicted_mask is a 2-D image; flatten it before checking unique values.
            unique_values = set(int(value) for value in predicted_mask.reshape(-1))
            if not unique_values.issubset({0, 255}):
                raise ValueError(
                    f"Prediction mask is not binary 0/255 for {image_rel}; "
                    f"found values: {sorted(unique_values)}"
                )
            if not cv2.imwrite(str(mask_path), predicted_mask):
                raise OSError(f"Failed to save predicted mask: {mask_path}")
            fold_success += 1

        if fold_success != len(test_meta):
            raise RuntimeError(
                f"Fold {fold_index}: saved {fold_success}/{len(test_meta)} predictions"
            )
        all_test_ids.extend(test_ids)
        print(f"Fold {fold_index}: successfully saved {fold_success} overlays and masks.")
        del predictor

    if len(all_test_ids) != EXPECTED_TOTAL_IMAGES or len(set(all_test_ids)) != EXPECTED_TOTAL_IMAGES:
        raise RuntimeError(
            f"OOF audit failed: found {len(all_test_ids)} test IDs and "
            f"{len(set(all_test_ids))} unique IDs; expected {EXPECTED_TOTAL_IMAGES}."
        )
    print("\nOOF prediction completed and audited: 526/526 unique images across five folds.")
    print(f"Output directory: {OUTPUT_BASE}")


if __name__ == "__main__":
    main()
