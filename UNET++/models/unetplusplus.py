"""
UNet++ model for PyTorch (pure PyTorch, no Lightning).
Uses segmentation_models_pytorch for the architecture.
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class UNetPlusPlus(nn.Module):
    """
    UNet++ model for binary semantic segmentation.
    Uses segmentation_models_pytorch as the backbone.
    """
    
    def __init__(
        self,
        encoder_name: str = "resnet34",
        encoder_weights: str = "imagenet",
        in_channels: int = 3,
        num_classes: int = 2,
        activation: str = None,
    ):
        """
        Initialize UNet++ model.
        
        Args:
            encoder_name: Name of the encoder backbone (e.g., 'resnet34', 'efficientnet-b0')
            encoder_weights: Pretrained weights for encoder ('imagenet' or None)
            in_channels: Number of input channels (3 for RGB)
            num_classes: Number of output classes (2 for binary segmentation)
            activation: Activation function for final layer (None for logits)
        """
        super(UNetPlusPlus, self).__init__()
        
        self.num_classes = num_classes
        self.encoder_name = encoder_name
        
        # Load UNet++ from segmentation_models_pytorch
        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=activation,  # None = logits, 'softmax' = probabilities
        )
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
        
        Returns:
            logits: Output tensor of shape (B, num_classes, H, W)
        """
        return self.model(x)
    
    def get_parameters(self):
        """Return all trainable parameters."""
        return self.parameters()