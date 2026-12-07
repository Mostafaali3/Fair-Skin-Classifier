"""
Model Builders & Checkpoint Loader for Fitzpatrick17k / Fitzpatrick17k-C 3-Class Models.

Supports both architectures evaluated in this repository:
  - ResNet-18 (3 classes: benign, malignant, non-neoplastic)
  - VGG-16    (3 classes: benign, malignant, non-neoplastic)
"""

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
from torchvision import models, transforms

CLASSES_3 = ["benign", "malignant", "non-neoplastic"]

# Standard ImageNet evaluation/training transform used across all experiments
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_resnet18_3class(
    checkpoint_path: Optional[Union[str, Path]] = None,
    pretrained: bool = False,
    device: str = "cpu",
) -> nn.Module:
    """Build a 3-class ResNet-18 model and optionally load a saved `.pth` state_dict."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES_3))
    if checkpoint_path is not None:
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    return model.to(device)


def build_vgg16_3class(
    checkpoint_path: Optional[Union[str, Path]] = None,
    pretrained: bool = False,
    device: str = "cpu",
) -> nn.Module:
    """Build a 3-class VGG-16 model and optionally load a saved `.pth` state_dict."""
    weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.vgg16(weights=weights)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, len(CLASSES_3))
    if checkpoint_path is not None:
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    return model.to(device)


if __name__ == "__main__":
    print("Available 3-class builders: build_resnet18_3class, build_vgg16_3class")
    print("Target classes:", CLASSES_3)
