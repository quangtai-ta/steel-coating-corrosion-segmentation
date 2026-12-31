"""
Config package for all models.
"""

from .base_config import (
    # Paths
    BASE_DIR,
    DATA_DIR,
    METADATA_PATH,
    CV_SPLITS_PATH,
    
    # Data
    IMAGE_SIZE,
    NUM_CLASSES,
    
    
    # Training
    BATCH_SIZE,
    EPOCHS,
    NUM_WORKERS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    PATIENCE, 
    # WARMUP_EPOCHS,
    
    # Model-specific
    MODEL_CONFIGS, 
    
    # Saving
    SAVE_DIR,
    LOG_DIR,
    
    # Device
    DEVICE,
)

__all__ = [
    'BASE_DIR',
    'DATA_DIR',
    'METADATA_PATH',
    'CV_SPLITS_PATH',
    'IMAGE_SIZE',
    'NUM_CLASSES',
    'AUGMENTATION',
    'BATCH_SIZE',
    'EPOCHS',
    'NUM_WORKERS',
    'LEARNING_RATE',
    'WEIGHT_DECAY',
    'PATIENCE',
    'MODEL_CONFIGS',
    'SAVE_DIR',
    'LOG_DIR',
    'DEVICE',
    # 'WARMUP_EPOCHS',
]