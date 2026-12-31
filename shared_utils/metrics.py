"""
Metrics used for all models
"""

import numpy as np
import torch

def compute_metrics(pred, target, num_classes=2):
    """
    Calculate Dice, IoU, Precision, Recall, Pixel Accuracy.
    """
    # Convert to numpy
    if isinstance(pred, torch.Tensor):
        pred = torch.argmax(pred, dim=1).cpu().numpy()
        target = target.cpu().numpy()
    else:
        pred = np.argmax(pred, axis=1)
    
    metrics = {}
    
    for class_id in range(num_classes):
        pred_mask = (pred == class_id)
        target_mask = (target == class_id)
        
        intersection = (pred_mask & target_mask).sum()
        union = (pred_mask | target_mask).sum()
        
        metrics[f'iou_class{class_id}'] = intersection / (union + 1e-7)
        metrics[f'dice_class{class_id}'] = 2 * intersection / (pred_mask.sum() + target_mask.sum() + 1e-7)
        metrics[f'precision_class{class_id}'] = intersection / (pred_mask.sum() + 1e-7)
        metrics[f'recall_class{class_id}'] = intersection / (target_mask.sum() + 1e-7)
    
    # Mean metrics (class 1 - corrosion)
    metrics['mean_iou'] = metrics.get('iou_class1', 0.0)
    metrics['mean_dice'] = metrics.get('dice_class1', 0.0)
    metrics['mean_precision'] = metrics.get('precision_class1', 0.0)
    metrics['mean_recall'] = metrics.get('recall_class1', 0.0)
    metrics['pixel_accuracy'] = float((pred == target).mean())
    
    return metrics

def compute_dice(pred, target, smooth=1e-7):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)

def compute_iou(pred, target, smooth=1e-7):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)