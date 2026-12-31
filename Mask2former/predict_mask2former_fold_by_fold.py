"""
Generate out-of-fold Mask2Former predictions for all five specimen-level CV folds.

Outputs:
  predictions_mask2former_cv_native_checked_final/
    fold1/overlays/
    fold1/masks/
    ...
    fold5/overlays/
    fold5/masks/

The script stops on the first error and performs a final 526-image OOF audit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if (candidate / "shared_utils").is_dir() and (candidate / "configs").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate project root containing shared_utils/ and configs."
    )

BASE_DIR = find_project_root()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from configs import CV_SPLITS_PATH, METADATA_PATH  # noqa: E402
from predict_mask2former_native_checked import Mask2FormerPredictor  # noqa: E402


EXPECTED_TOTAL_IMAGES = 526
EXPECTED_FOLD_IMAGE_COUNTS = [114, 107, 95, 114, 96]
OUTPUT_BASE = Path("./predictions_mask2former_cv_native_checked_final")


def resolve_project_file(path_value) -> Path:
    path = Path(path_value)
    if path.is_absolute() or path.exists():
        return path
    candidate = BASE_DIR / path
    return candidate if candidate.exists() else path


def ordered_test_rows(metadata: pd.DataFrame, image_ids, fold_number: int):
    ids = [str(value).strip() for value in image_ids]
    indexed = metadata.copy()
    indexed["specimen_id"] = indexed["specimen_id"].astype(str).str.strip()

    if indexed["specimen_id"].duplicated().any():
        duplicates = indexed.loc[
            indexed["specimen_id"].duplicated(keep=False), "specimen_id"
        ].tolist()
        raise ValueError(
            f"Duplicate specimen_id values in metadata.csv: {duplicates[:10]}"
        )

    indexed = indexed.set_index("specimen_id", drop=False)
    missing = [value for value in ids if value not in indexed.index]
    if missing:
        raise ValueError(
            f"Fold {fold_number}: {len(missing)} test IDs are absent from metadata: "
            f"{missing[:10]}"
        )
    return indexed.loc[ids].reset_index(drop=True)


def main():
    cv_path = resolve_project_file(CV_SPLITS_PATH)
    metadata_path = resolve_project_file(METADATA_PATH)

    with cv_path.open("r", encoding="utf-8") as handle:
        cv_splits = json.load(handle)
    if not isinstance(cv_splits, list) or len(cv_splits) != 5:
        raise ValueError(
            f"Expected exactly five CV folds in {cv_path}; "
            f"found {len(cv_splits) if isinstance(cv_splits, list) else type(cv_splits)}."
        )

    metadata = pd.read_csv(metadata_path)
    required = {"specimen_id", "image_path"}
    missing_columns = required - set(metadata.columns)
    if missing_columns:
        raise ValueError(
            f"metadata.csv is missing required columns: {sorted(missing_columns)}"
        )
    if len(metadata) != EXPECTED_TOTAL_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_IMAGES} metadata rows, found {len(metadata)}."
        )

    metadata["specimen_id"] = metadata["specimen_id"].astype(str).str.strip()
    if metadata["specimen_id"].duplicated().any():
        raise ValueError("metadata.csv contains duplicate specimen_id values.")

    all_predicted_ids = []
    fold_counts = []

    print("=" * 72)
    print("Mask2Former native set-prediction: five-fold OOF inference")
    print(f"Project root: {BASE_DIR}")
    print(f"CV splits: {cv_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Output: {OUTPUT_BASE.resolve()}")
    print("=" * 72)

    for fold_index, fold_data in enumerate(cv_splits, start=1):
        test_ids = fold_data.get("test", {}).get("specimens", [])
        if not test_ids:
            raise ValueError(f"Fold {fold_index} has no test specimen IDs.")

        test_meta = ordered_test_rows(metadata, test_ids, fold_index)
        expected_count = EXPECTED_FOLD_IMAGE_COUNTS[fold_index - 1]
        if len(test_meta) != expected_count:
            raise ValueError(
                f"Fold {fold_index}: expected {expected_count} test images, "
                f"found {len(test_meta)}."
            )

        filenames = test_meta["image_path"].map(lambda value: Path(str(value)).stem)
        if filenames.duplicated().any():
            duplicates = filenames[filenames.duplicated(keep=False)].tolist()
            raise ValueError(
                f"Fold {fold_index}: duplicate image filename stems would overwrite "
                f"prediction masks: {duplicates[:10]}"
            )

        fold_dir = OUTPUT_BASE / f"fold{fold_index}"
        overlay_dir = fold_dir / "overlays"
        mask_dir = fold_dir / "masks"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nFold {fold_index}: {len(test_meta)} held-out images")
        predictor = Mask2FormerPredictor(fold=fold_index)

        fold_ids = []
        for row in test_meta.itertuples(index=False):
            image_id = str(row.specimen_id).strip()
            image_path = str(row.image_path)
            stem = Path(image_path).stem

            overlay_path = overlay_dir / f"{stem}_overlay.png"
            mask_path = mask_dir / f"{stem}.png"

            predicted_mask = predictor.predict_single(
                image_path, save_path=overlay_path, return_mask=True
            )
            if not isinstance(predicted_mask, np.ndarray):
                raise TypeError(
                    f"Fold {fold_index}, image {image_id}: prediction is not a NumPy array."
                )
            if predicted_mask.ndim != 2:
                raise ValueError(
                    f"Fold {fold_index}, image {image_id}: expected a 2D mask, "
                    f"got shape {predicted_mask.shape}."
                )
            unique_values = set(np.unique(predicted_mask.reshape(-1)).tolist())
            if not unique_values.issubset({0, 255}):
                raise ValueError(
                    f"Fold {fold_index}, image {image_id}: non-binary mask values "
                    f"found: {sorted(unique_values)[:10]}"
                )
            if predicted_mask.size == 0:
                raise ValueError(
                    f"Fold {fold_index}, image {image_id}: predicted mask is empty."
                )

            saved = cv2.imwrite(str(mask_path), predicted_mask)
            if not saved:
                raise OSError(f"Failed to save predicted mask: {mask_path}")

            # Read back the PNG to verify the saved mask remains binary and readable.
            saved_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if saved_mask is None or saved_mask.shape != predicted_mask.shape:
                raise OSError(f"Saved mask could not be read back correctly: {mask_path}")
            saved_values = set(np.unique(saved_mask.reshape(-1)).tolist())
            if not saved_values.issubset({0, 255}):
                raise ValueError(
                    f"Saved mask {mask_path} is not binary: {sorted(saved_values)}"
                )

            fold_ids.append(image_id)
            all_predicted_ids.append(image_id)

        if len(fold_ids) != expected_count:
            raise RuntimeError(
                f"Fold {fold_index}: saved {len(fold_ids)} predictions; "
                f"expected {expected_count}."
            )
        fold_counts.append(len(fold_ids))
        print(
            f"Fold {fold_index} completed: {len(fold_ids)} masks and overlays saved."
        )

        del predictor

    if len(all_predicted_ids) != EXPECTED_TOTAL_IMAGES:
        raise RuntimeError(
            f"OOF audit failed: predicted {len(all_predicted_ids)} images, "
            f"expected {EXPECTED_TOTAL_IMAGES}."
        )

    id_series = pd.Series(all_predicted_ids, dtype="string")
    duplicate_ids = id_series[id_series.duplicated(keep=False)].unique().tolist()
    metadata_ids = set(metadata["specimen_id"].astype(str))
    predicted_id_set = set(all_predicted_ids)
    missing_ids = sorted(metadata_ids - predicted_id_set)
    unexpected_ids = sorted(predicted_id_set - metadata_ids)

    if duplicate_ids:
        raise RuntimeError(f"OOF audit found duplicate image IDs: {duplicate_ids[:10]}")
    if missing_ids:
        raise RuntimeError(f"OOF audit found missing image IDs: {missing_ids[:10]}")
    if unexpected_ids:
        raise RuntimeError(
            f"OOF audit found unexpected image IDs: {unexpected_ids[:10]}"
        )

    audit = {
        "model": "Mask2Former",
        "checkpoint_type": "native_set_prediction",
        "n_folds": 5,
        "total_images": len(all_predicted_ids),
        "fold_image_counts": fold_counts,
        "unique_image_ids": len(predicted_id_set),
        "duplicates": 0,
        "missing": 0,
        "unexpected": 0,
        "mask_encoding": [0, 255],
        "mask_format": "PNG",
        "output_directory": str(OUTPUT_BASE.resolve()),
    }
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    audit_path = OUTPUT_BASE / "oof_prediction_audit.json"
    with audit_path.open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print("OOF AUDIT PASSED")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"Audit saved: {audit_path.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
