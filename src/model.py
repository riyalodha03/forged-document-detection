"""
Model definitions. We use ResNet18 pretrained on ImageNet, with a custom
classification head suited for binary classification.
"""
import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes=2, pretrained=True, dropout=0.3):
    """
    Build a ResNet18 with a two-layer classification head.

    Args:
        num_classes: Output dimension (2 for binary).
        pretrained: If True, load ImageNet weights (transfer learning).
        dropout: Dropout probability in the custom head (regularization).

    Returns:
        nn.Module
    """
    if pretrained:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
    else:
        weights = None
    model = models.resnet18(weights=weights)

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout),
        nn.Linear(128, num_classes),
    )
    return model


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
