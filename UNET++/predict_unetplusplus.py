"""
UNet++ (MobileNetV2) inference helper.
Loads checkpoints produced by train_unetplusplus_ddp_checked_final.py.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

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

from configs import DEVICE, SAVE_DIR, MODEL_CONFIGS
from shared_utils.augmentation import get_val_transform

DATASET_DIR = BASE_DIR / "dataset"


def checkpoint_root():
    configured = Path(SAVE_DIR)
    if not configured.is_absolute():
        configured = BASE_DIR / configured
    return configured / "unetpp_cv_checked_final"


class UNetPlusPlusPredictor:
    def __init__(self, fold=1, checkpoint_path=None):
        if not 1 <= int(fold) <= 5:
            raise ValueError(f"fold must be between 1 and 5, got {fold}")
        self.fold = int(fold)
        self.device = torch.device(DEVICE)
        if checkpoint_path is None:
            checkpoint_path = checkpoint_root() / f"fold{self.fold}_best.pth"
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_absolute():
            self.checkpoint_path = (BASE_DIR / self.checkpoint_path).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"UNet++ checkpoint not found: {self.checkpoint_path}")

        mc = MODEL_CONFIGS.get("unetpp", {})
        self.encoder_name = mc.get("encoder_name", "mobilenet_v2")
        self.model = self._load_model()
        self.transform = get_val_transform()

        print(f"Encoder: {self.encoder_name}")
        print(f"Device: {self.device}")
        print(f"Checkpoint: {self.checkpoint_path}")
        print("UNet++ model loaded successfully.")

    def _load_model(self):
        model = smp.UnetPlusPlus(
            encoder_name=self.encoder_name,
            encoder_weights=None,
            in_channels=3,
            classes=2,
        )
        checkpoint = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=False
        )
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise KeyError(
                f"Checkpoint must contain a 'model' state_dict: {self.checkpoint_path}"
            )
        saved_fold = checkpoint.get("fold")
        if saved_fold is not None and int(saved_fold) != self.fold:
            raise ValueError(
                f"Checkpoint fold mismatch: requested fold {self.fold}, "
                f"but checkpoint records fold {saved_fold}"
            )
        state_dict = checkpoint["model"]
        model.load_state_dict(state_dict, strict=True)
        model.to(self.device)
        model.eval()
        if saved_fold is not None:
            print(
                f"Checkpoint metadata: fold={saved_fold}, "
                f"epoch={checkpoint.get('epoch', 'unknown')}"
            )
        return model

    def _resolve_image_path(self, image_path):
        p = Path(image_path)
        candidates = [p] if p.is_absolute() else [p, DATASET_DIR / p, BASE_DIR / p]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        tried = "\n".join(f"  {candidate}" for candidate in candidates)
        raise FileNotFoundError(f"Cannot read image: {image_path}\nTried:\n{tried}")

    def predict_single(self, image_path, save_path=None, return_mask=True):
        img_path = self._resolve_image_path(image_path)
        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"OpenCV could not read image: {img_path}")
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        original_size = (image.shape[1], image.shape[0])

        transformed = self.transform(
            image=image,
            mask=np.zeros((image.shape[0], image.shape[1]), dtype=np.int64),
        )
        tensor = transformed["image"].unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)
            prediction = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

        prediction = cv2.resize(
            prediction.astype(np.uint8), original_size, interpolation=cv2.INTER_NEAREST
        )
        mask_binary = (prediction > 0).astype(np.uint8) * 255

        if save_path is not None:
            self._save_overlay(image, mask_binary, save_path)
        return mask_binary if return_mask else None

    @staticmethod
    def _save_overlay(image, mask, save_path):
        overlay = image.copy()
        overlay[mask > 0] = [255, 0, 0]
        blended = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(
            str(save_path), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
        )
        if not ok:
            raise OSError(f"Failed to save overlay: {save_path}")

    def predict_folder(self, input_dir, output_dir=None):
        from tqdm import tqdm

        input_dir = Path(input_dir)
        if not input_dir.exists():
            input_dir = DATASET_DIR / input_dir
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        output_dir = Path(output_dir or "./predictions_unetpp")
        output_dir.mkdir(parents=True, exist_ok=True)

        image_files = sorted(
            p for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
        )
        if not image_files:
            raise RuntimeError(f"No image files found in: {input_dir}")
        for image_path in tqdm(image_files, desc="Predicting"):
            self.predict_single(
                image_path, save_path=output_dir / f"{image_path.stem}_pred.png"
            )
        print(f"Predictions saved to: {output_dir}")


if __name__ == "__main__":
    predictor = UNetPlusPlusPredictor(fold=1)
    predictor.predict_folder(DATASET_DIR / "images")
