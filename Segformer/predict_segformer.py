"""
SegFormer single-task predictor for the corrected five-fold CV checkpoints.

Inference preprocessing and prediction operations are kept consistent with the
original SegFormer predictor: get_val_transform(), bilinear interpolation of
the two-class logits to the original image size, and argmax segmentation.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from configs import DEVICE, SAVE_DIR, MODEL_CONFIGS
from shared_utils.augmentation import get_val_transform


def _resolve_project_path(value, description):
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [path, BASE_DIR / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not resolve {description}. Tried: {tried}")


def _default_checkpoint_dir():
    save_dir = Path(SAVE_DIR).expanduser()
    if not save_dir.is_absolute():
        save_dir = BASE_DIR / save_dir
    return (save_dir / "segformer_cv_corrected_loss").resolve()


class SegFormerPredictor:
    def __init__(self, fold=1, checkpoint_path=None, device=None):
        if int(fold) not in range(1, 6):
            raise ValueError(f"fold must be 1..5; got {fold}")

        self.fold = int(fold)
        self.device = torch.device(device if device is not None else DEVICE)
        self.model_name = str(
            MODEL_CONFIGS["segformer"].get("model_name", "nvidia/mit-b0")
        )

        if checkpoint_path is None:
            checkpoint_path = (
                _default_checkpoint_dir() / f"fold{self.fold}_best.pth"
            )
        self.checkpoint_path = Path(checkpoint_path).expanduser()
        if not self.checkpoint_path.is_absolute():
            self.checkpoint_path = (
                BASE_DIR / self.checkpoint_path
            ).resolve()

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                "Corrected SegFormer CV checkpoint not found:\n"
                f"{self.checkpoint_path}\n"
                "Expected the output of train_segformer_ddp_final.py under "
                "SAVE_DIR/segformer_cv_corrected_loss/. Do not use the "
                "legacy SAVE_DIR/segformer/ checkpoints."
            )

        self.model = self._load_model()
        self.transform = get_val_transform()

        print(f"Device: {self.device}")
        print(f"Fold: {self.fold}")
        print(f"Checkpoint: {self.checkpoint_path}")
        print(f"Model: {self.model_name}")
        print("SegFormer checkpoint loaded successfully.")

    def _load_model(self):
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise RuntimeError(
                f"Unexpected checkpoint structure: {self.checkpoint_path}"
            )

        recorded_fold = checkpoint.get("fold")
        if recorded_fold is not None and int(recorded_fold) != self.fold:
            raise RuntimeError(
                f"Fold mismatch: requested fold {self.fold}, but checkpoint "
                f"records fold {recorded_fold}."
            )

        recorded_model = checkpoint.get("model_name")
        if recorded_model is not None and str(recorded_model) != self.model_name:
            raise RuntimeError(
                "Model mismatch between checkpoint and configs.py: "
                f"checkpoint={recorded_model!r}, config={self.model_name!r}."
            )

        objective = checkpoint.get("training_objective")
        if objective is not None and objective != "pixelwise_cross_entropy":
            raise RuntimeError(
                f"Unexpected SegFormer training objective: {objective!r}"
            )

        num_labels = checkpoint.get("num_labels")
        if num_labels is not None and int(num_labels) != 2:
            raise RuntimeError(
                f"Expected a two-class checkpoint, got num_labels={num_labels}."
            )

        model = SegformerForSemanticSegmentation.from_pretrained(
            self.model_name,
            num_labels=2,
            ignore_mismatched_sizes=True,
        )
        model.load_state_dict(checkpoint["model"], strict=True)
        model.to(self.device)
        model.eval()
        return model

    def _resolve_image_path(self, image_path):
        path = Path(image_path).expanduser()
        if path.is_absolute():
            candidates = [path]
        else:
            candidates = [path, Path.cwd() / path, BASE_DIR / path]
            dataset_dir = BASE_DIR / "dataset"
            if dataset_dir.is_dir():
                candidates.append(dataset_dir / path)

        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(
            f"Cannot read image {image_path!r}. Tried: "
            + ", ".join(str(p) for p in candidates)
        )

    @torch.inference_mode()
    def predict_single(self, image_path, save_path=None, return_mask=True):
        image_path = self._resolve_image_path(image_path)
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"OpenCV could not read: {image_path}")

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        original_height, original_width = image_rgb.shape[:2]

        transformed = self.transform(
            image=image_rgb,
            mask=np.zeros((original_height, original_width), dtype=np.int64),
        )
        pixel_values = transformed["image"].unsqueeze(0).to(self.device)

        outputs = self.model(pixel_values=pixel_values)
        logits = F.interpolate(
            outputs.logits,
            size=(original_height, original_width),
            mode="bilinear",
            align_corners=False,
        )
        prediction = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
        mask = (prediction > 0).astype(np.uint8) * 255

        if save_path is not None:
            self._save_overlay(image_rgb, mask, save_path)

        return mask if return_mask else None

    @staticmethod
    def _save_overlay(image_rgb, mask, save_path):
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        overlay = image_rgb.copy()
        overlay[mask > 0] = [255, 0, 0]
        blended = cv2.addWeighted(image_rgb, 0.7, overlay, 0.3, 0)
        success = cv2.imwrite(
            str(save_path),
            cv2.cvtColor(blended, cv2.COLOR_RGB2BGR),
        )
        if not success:
            raise IOError(f"Failed to save overlay: {save_path}")
