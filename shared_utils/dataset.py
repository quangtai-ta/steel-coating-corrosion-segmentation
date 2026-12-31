"""
Unified Dataset for all models.
"""

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

# =============================================================================
# FIX: Base directory for data
# =============================================================================

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'dataset'


class CorrosionDataset(Dataset):
    """
    Unified Dataset for all models.
    Reads images and masks from dataset/ folder.
    """
    
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        
        assert len(self.image_paths) == len(self.mask_paths), \
            f"Images ({len(self.image_paths)}) != Masks ({len(self.mask_paths)})"
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
    # ===== FIX: Add DATA_DIR prefix =====
        img_path = DATA_DIR / self.image_paths[idx]
        mask_path = DATA_DIR / self.mask_paths[idx]
        
        # Read image
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Cannot read: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Read mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Cannot read: {mask_path}")
        
        # Binary: 0/1
        mask = (mask > 0).astype(np.int64)
        
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            # ===== FIX: Chuyển mask sang long =====
            mask = transformed['mask'].long()
        else:
            # ===== FIX: Chuyển mask sang long =====
            mask = torch.tensor(mask, dtype=torch.long)
        
        return image, mask


def create_dataloaders(train_images, train_masks, val_images, val_masks,
                       test_images, test_masks, batch_size=4, num_workers=8):
    """
    Create dataloaders for train/val/test.
    """
    from .augmentation import get_train_transform, get_val_transform
    
    train_transform = get_train_transform()
    val_transform = get_val_transform()
    
    train_dataset = CorrosionDataset(train_images, train_masks, transform=train_transform)
    val_dataset = CorrosionDataset(val_images, val_masks, transform=val_transform)
    test_dataset = CorrosionDataset(test_images, test_masks, transform=val_transform)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, test_loader



class MultiTaskCorrosionDataset(Dataset):
    """
    Dataset for multi-task learning: returns image, mask, and rust_percentage.
    """
    def __init__(self, image_paths, mask_paths, rust_percentages, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.rust_percentages = rust_percentages  # list of float
        self.transform = transform
        
        assert len(self.image_paths) == len(self.mask_paths) == len(self.rust_percentages), \
            "Mismatch in number of images, masks, and rust percentages"
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        img_path = DATA_DIR / self.image_paths[idx]
        mask_path = DATA_DIR / self.mask_paths[idx]
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Cannot read: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load mask
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Cannot read: {mask_path}")
        mask = (mask > 0).astype(np.int64)
        
        # Rust percentage
        rust = self.rust_percentages[idx]
        
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
            # mask is now a tensor of shape (1, H, W), we squeeze to (H, W)
            mask = mask.squeeze(0).long()
        
        return image, mask, torch.tensor(rust, dtype=torch.float32)