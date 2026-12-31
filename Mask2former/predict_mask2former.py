"""
Inference helper for native set-prediction Mask2Former CV checkpoints.
Uses the same semantic-score conversion as the training/validation pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import Mask2FormerForUniversalSegmentation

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

from configs import DEVICE, SAVE_DIR, MODEL_CONFIGS  # noqa: E402
from shared_utils.augmentation import get_val_transform  # noqa: E402
from mask2former_native_utils import (  # noqa: E402
    TRAINING_OBJECTIVE,
    mask2former_semantic_scores,
)

# Match the trainer exactly: OUTPUT_DIR = Path(SAVE_DIR) / "mask2former_native".
CHECKPOINT_DIR = Path(SAVE_DIR) / "mask2former_native"
DATASET_DIR = BASE_DIR / "dataset"


def _resolve_config_path(path_value) -> Path:
    path = Path(path_value)
    if path.is_absolute() or path.exists():
        return path
    candidate = BASE_DIR / path
    return candidate if candidate.exists() else path


class Mask2FormerPredictor:
    def __init__(self, fold: int = 1, checkpoint_path=None):
        if not 1 <= int(fold) <= 5:
            raise ValueError(f"fold must be between 1 and 5, got {fold}.")

        self.fold = int(fold)
        self.device = torch.device(DEVICE)

        if checkpoint_path is None:
            checkpoint_path = CHECKPOINT_DIR / f"fold{self.fold}_best.pth"
        self.checkpoint_path = _resolve_config_path(checkpoint_path)

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Native Mask2Former checkpoint not found: {self.checkpoint_path}\n"
                f"Expected trainer output: {CHECKPOINT_DIR / f'fold{self.fold}_best.pth'}"
            )

        mc = MODEL_CONFIGS["mask2former"]
        self.model_name = mc.get(
            "model_name", "facebook/mask2former-swin-tiny-coco-panoptic"
        )
        self.local_files_only = bool(mc.get("local_files_only", True))

        self.model = self._load_model()
        self.transform = get_val_transform()

        print(f"Device: {self.device}")
        print(f"Model: {self.model_name}")
        print(f"Checkpoint: {self.checkpoint_path}")
        print(f"Training objective: {TRAINING_OBJECTIVE}")
        print("Native Mask2Former checkpoint loaded successfully.")

    def _load_model(self):
        checkpoint = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=False
        )
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise ValueError("Checkpoint does not contain the expected 'model' state_dict.")
        if int(checkpoint.get("fold", -1)) != self.fold:
            raise ValueError(
                f"Checkpoint fold mismatch: requested fold {self.fold}, "
                f"but checkpoint records fold {checkpoint.get('fold')}."
            )
        if int(checkpoint.get("num_semantic_classes", -1)) != 2:
            raise ValueError(
                "Checkpoint is not a two-semantic-class native Mask2Former checkpoint."
            )
        if checkpoint.get("training_objective") != TRAINING_OBJECTIVE:
            raise ValueError(
                "Checkpoint training_objective does not match the installed "
                "mask2former_native_utils objective. Check that this is the "
                "native set-prediction checkpoint, not a legacy checkpoint."
            )

        model = Mask2FormerForUniversalSegmentation.from_pretrained(
            self.model_name,
            num_labels=2,
            ignore_mismatched_sizes=True,
            local_files_only=self.local_files_only,
        )
        model.load_state_dict(checkpoint["model"], strict=True)
        model.to(self.device)
        model.eval()
        return model

    def _resolve_image_path(self, image_path) -> Path:
        p = Path(image_path)
        candidates = []
        if p.is_absolute():
            candidates.append(p)
        else:
            candidates.extend((p, DATASET_DIR / p, BASE_DIR / p))
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        tried = "\n".join(f"  {candidate}" for candidate in candidates)
        raise FileNotFoundError(
            f"Cannot read image: {image_path}\nTried:\n{tried}"
        )

    @torch.inference_mode()
    def predict_single(self, image_path, save_path=None, return_mask=True):
        img_path = self._resolve_image_path(image_path)
        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"OpenCV could not read image: {img_path}")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        height, width = image_rgb.shape[:2]
        transformed = self.transform(
            image=image_rgb,
            mask=np.zeros((height, width), dtype=np.uint8),
        )
        tensor = transformed["image"].unsqueeze(0).to(self.device)

        outputs = self.model(pixel_values=tensor)
        # This is the same conversion used by the trainer's validation loop.
        semantic_scores = mask2former_semantic_scores(
            outputs, target_size=(height, width)
        )
        prediction = semantic_scores.argmax(dim=1).squeeze(0).cpu().numpy()
        mask_binary = (prediction == 1).astype(np.uint8) * 255

        if save_path is not None:
            self._save_overlay(image_rgb, mask_binary, save_path)

        return mask_binary if return_mask else None

    @staticmethod
    def _save_overlay(image_rgb, mask_binary, save_path):
        overlay = image_rgb.copy()
        overlay[mask_binary > 0] = [255, 0, 0]
        blended = cv2.addWeighted(image_rgb, 0.7, overlay, 0.3, 0)
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(
            str(save_path), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
        )
        if not ok:
            raise OSError(f"Failed to save overlay: {save_path}")

    def predict_folder(self, input_dir, output_dir=None):
        input_dir = Path(input_dir)
        if not input_dir.is_absolute() and not input_dir.exists():
            input_dir = DATASET_DIR / input_dir
        if not input_dir.is_dir():
            raise NotADirectoryError(f"Input directory not found: {input_dir}")

        output_dir = Path(output_dir or "./predictions_mask2former_native_checked")
        output_dir.mkdir(parents=True, exist_ok=True)

        image_files = sorted(
            path for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"
            }
        )
        if not image_files:
            raise FileNotFoundError(f"No supported images found in {input_dir}")

        for image_path in image_files:
            overlay_path = output_dir / f"{image_path.stem}_overlay.png"
            self.predict_single(image_path, save_path=overlay_path)
        print(f"Predictions saved to: {output_dir}")


if __name__ == "__main__":
    predictor = Mask2FormerPredictor(fold=1)
    predictor.predict_folder(DATASET_DIR / "images")
