"""Inference helper for the checked-final DeepLabV3+ five-fold CV checkpoints.

The checkpoint directory is resolved in exactly the same way as in
train_deeplabv3plus_ddp_checked_final.py:
    <project_root>/<SAVE_DIR>/deeplabv3plus_cv_checked_final/
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from tqdm import tqdm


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

from configs import DEVICE, SAVE_DIR, MODEL_CONFIGS  # noqa: E402
from shared_utils.augmentation import get_val_transform  # noqa: E402
from shared_utils.dataset import DATA_DIR  # noqa: E402


def resolve_from_project(path_value: str | Path) -> Path:
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def checkpoint_root() -> Path:
    return resolve_from_project(SAVE_DIR) / "deeplabv3plus_cv_checked_final"


class DeepLabV3PlusPredictor:
    def __init__(self, fold: int = 1, checkpoint_path: str | Path | None = None):
        if not 1 <= int(fold) <= 5:
            raise ValueError(f"fold must be in 1..5, got {fold}")
        self.fold = int(fold)
        self.device = torch.device(DEVICE)

        if checkpoint_path is None:
            checkpoint_path = checkpoint_root() / f"fold{self.fold}_best.pth"
        self.checkpoint_path = Path(checkpoint_path).expanduser()
        if not self.checkpoint_path.is_absolute():
            self.checkpoint_path = (BASE_DIR / self.checkpoint_path).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"DeepLabV3+ checkpoint for fold {self.fold} was not found:\n"
                f"{self.checkpoint_path}\n"
                f"Expected checkpoint directory: {checkpoint_root()}"
            )

        self.model = self._load_model()
        self.transform = get_val_transform()
        print(f"Device: {self.device}")
        print(f"Checkpoint: {self.checkpoint_path}")
        print("DeepLabV3+ model loaded successfully.")

    def _load_model(self) -> torch.nn.Module:
        backbone = MODEL_CONFIGS["deeplabv3plus"].get("backbone", "mobilenet_v2")
        model = smp.DeepLabV3Plus(
            encoder_name=backbone,
            encoder_weights=None,
            in_channels=3,
            classes=2,
        )

        # The checked-final trainer saves model.module.state_dict() under "model".
        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise KeyError(
                f"Unexpected checkpoint format at {self.checkpoint_path}; expected key 'model'."
            )
        saved_fold = checkpoint.get("fold")
        if saved_fold is not None and int(saved_fold) != self.fold:
            raise ValueError(
                f"Checkpoint fold mismatch: requested fold {self.fold}, "
                f"but checkpoint metadata says fold {saved_fold}."
            )
        # Strict loading prevents silently evaluating a partially loaded model.
        model.load_state_dict(checkpoint["model"], strict=True)
        model.to(self.device)
        model.eval()
        print(f"Backbone: {backbone}")
        if saved_fold is not None:
            print(f"Checkpoint metadata: fold={saved_fold}, epoch={checkpoint.get('epoch')} ")
        return model

    def _resolve_image_path(self, image_path: str | Path) -> Path:
        path = Path(image_path).expanduser()
        candidates = []
        if path.is_absolute():
            candidates.append(path)
        else:
            candidates.extend([path, resolve_from_project(DATA_DIR) / path, BASE_DIR / path])
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(
            f"Cannot read image {image_path!s}. Checked: "
            + "; ".join(str(p) for p in candidates)
        )

    @torch.inference_mode()
    def predict_single(
        self,
        image_path: str | Path,
        save_path: str | Path | None = None,
        return_mask: bool = True,
    ) -> np.ndarray | None:
        img_path = self._resolve_image_path(image_path)
        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"OpenCV could not decode image: {img_path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        original_size = (image_rgb.shape[1], image_rgb.shape[0])

        transformed = self.transform(
            image=image_rgb,
            mask=np.zeros(image_rgb.shape[:2], dtype=np.int64),
        )
        tensor = transformed["image"].unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        prediction = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        # Restore the original image dimensions using nearest-neighbour interpolation.
        prediction = cv2.resize(prediction, original_size, interpolation=cv2.INTER_NEAREST)
        mask_binary = (prediction > 0).astype(np.uint8) * 255

        if save_path is not None:
            self._save_overlay(image_rgb, mask_binary, save_path)
        return mask_binary if return_mask else None

    @staticmethod
    def _save_overlay(image_rgb: np.ndarray, mask: np.ndarray, save_path: str | Path) -> None:
        overlay = image_rgb.copy()
        overlay[mask > 0] = [255, 0, 0]
        blended = cv2.addWeighted(image_rgb, 0.7, overlay, 0.3, 0)
        destination = Path(save_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        success = cv2.imwrite(str(destination), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))
        if not success:
            raise OSError(f"Failed to write overlay image: {destination}")

    def predict_folder(self, input_dir: str | Path, output_dir: str | Path | None = None) -> None:
        directory = Path(input_dir).expanduser()
        if not directory.is_dir():
            directory = resolve_from_project(DATA_DIR) / directory
        if not directory.is_dir():
            raise FileNotFoundError(f"Input directory does not exist: {directory}")

        destination = Path(output_dir) if output_dir is not None else BASE_DIR / "predictions"
        destination.mkdir(parents=True, exist_ok=True)
        image_files = sorted(
            p for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
        )
        if not image_files:
            raise RuntimeError(f"No supported image files found in {directory}")
        for image_path in tqdm(image_files, desc="Predicting"):
            self.predict_single(image_path, save_path=destination / f"{image_path.stem}_pred.png")
        print(f"Predictions saved to: {destination}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Predict with a checked-final DeepLabV3+ fold checkpoint.")
    parser.add_argument("--fold", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--input-dir", required=True, help="Directory containing input images")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    predictor = DeepLabV3PlusPredictor(fold=args.fold)
    predictor.predict_folder(args.input_dir, args.output_dir)
