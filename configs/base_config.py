"""
Base configuration for all models.
"""

import os
from pathlib import Path
import torch

# =============================================================================
# PATHS
# =============================================================================

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'dataset'

METADATA_PATH = DATA_DIR / 'metadata.csv'
CV_SPLITS_PATH = DATA_DIR / 'cv_splits_v2.json'

# =============================================================================
# DATA
# =============================================================================

IMAGE_SIZE = (640, 640)
NUM_CLASSES = 2

# =============================================================================
# AUGMENTATION
# =============================================================================

# AUGMENTATION = {
#     'flip_prob': 0.5,
#     'rotation_degree': 10,
#     'brightness_range': 0.2,
#     'contrast_range': 0.2,
#     'saturation_range': 0.2,
#     'hue_range': 0.015,
#     'normalize_mean': [0.485, 0.456, 0.406],
#     'normalize_std': [0.229, 0.224, 0.225],
# }

# =============================================================================
# TRAINING
# =============================================================================

BATCH_SIZE = 4 
EPOCHS = 100
NUM_WORKERS = 8
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 30
# WARMUP_EPOCHS = 10  ############ Just use for Multi task UNET++, comment it when train  other models
# =============================================================================
# MODEL-SPECIFIC CONFIGS - UNIFIED FOR ALL MODELS
# =============================================================================

MODEL_CONFIGS = {
    'deeplabv3plus': {
        'backbone': 'mobilenet_v2', # 'resnet18', 'resnet34'
        'pretrained': True,
    },
    'unetpp': {
        'encoder_name': 'mobilenet_v2',    # 'resnet18', 'resnet34'
        'encoder_weights': 'imagenet',
        
    },
    'segformer': {
        'model_name': 'nvidia/mit-b0', #'nvidia/mit-b2', 'nvidia/mit-b3'
    },
    'mask2former': {
            'model_name': 'facebook/mask2former-swin-tiny-coco-panoptic', #'facebook/mask2former-swin-small-coco-panoptic'
        },
}

# =============================================================================
# SAVING
# =============================================================================

SAVE_DIR = BASE_DIR / 'runs'
LOG_DIR = BASE_DIR / 'logs'

# =============================================================================
# DEVICE
# =============================================================================

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'