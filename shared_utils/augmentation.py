"""
Unified augmentation for all models.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

# =============================================================================
# CONFIG
# =============================================================================

AUGMENTATION_CONFIG = {
    'flip_prob': 0.5,
    'rotation_degree': 10,
    'brightness_range': 0.2,
    'contrast_range': 0.2,
    'saturation_range': 0.2,
    'hue_range': 0.015,
    'image_size': (640, 640),
    'normalize_mean': [0.485, 0.456, 0.406],
    'normalize_std': [0.229, 0.224, 0.225],
}

# =============================================================================
# TRANSFORMS
# =============================================================================

def get_train_transform():
    """
    Train transforms with augmentation.
    Uses HorizontalFlip (compatible with latest albumentations).
    """
    return A.Compose([
        A.HorizontalFlip(p=AUGMENTATION_CONFIG['flip_prob']),
        A.Rotate(limit=AUGMENTATION_CONFIG['rotation_degree'], p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=AUGMENTATION_CONFIG['brightness_range'],
            contrast_limit=AUGMENTATION_CONFIG['contrast_range'],
            p=0.5
        ),
        A.HueSaturationValue(
            hue_shift_limit=int(AUGMENTATION_CONFIG['hue_range'] * 100),
            sat_shift_limit=int(AUGMENTATION_CONFIG['saturation_range'] * 100),
            val_shift_limit=int(AUGMENTATION_CONFIG['brightness_range'] * 100),
            p=0.5
        ),
        A.Resize(
            height=AUGMENTATION_CONFIG['image_size'][0],
            width=AUGMENTATION_CONFIG['image_size'][1]
        ),
        A.Normalize(
            mean=AUGMENTATION_CONFIG['normalize_mean'],
            std=AUGMENTATION_CONFIG['normalize_std']
        ),
        ToTensorV2(),
    ])

def get_val_transform():
    """
    Validation/Test transforms.
    No augmentation, only resize and normalize.
    """
    return A.Compose([
        A.Resize(
            height=AUGMENTATION_CONFIG['image_size'][0],
            width=AUGMENTATION_CONFIG['image_size'][1]
        ),
        A.Normalize(
            mean=AUGMENTATION_CONFIG['normalize_mean'],
            std=AUGMENTATION_CONFIG['normalize_std']
        ),
        ToTensorV2(),
    ])