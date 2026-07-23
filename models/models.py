"""
models.py

Model definitions for ConcreteVision.

Author: Somya Raj
"""

import torch.nn as nn
import timm
from torchvision.models import resnet50, ResNet50_Weights


# ==========================================================
# ResNet50
# ==========================================================

def get_resnet50(num_classes=5):

    model = resnet50(weights=ResNet50_Weights.DEFAULT)

    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes)
    )

    return model


# ==========================================================
# Swin Transformer
# ==========================================================

def get_swin_model(num_classes=5):

    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=True,
        num_classes=num_classes
    )

    return model