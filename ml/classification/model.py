"""Classifier factory (ResNet50, EfficientNet-B0, DenseNet121)."""
from __future__ import annotations

ARCHS = ("resnet50", "efficientnet_b0", "densenet121")


def build_classifier(arch: str, num_classes: int, pretrained: bool = False):
    import torch.nn as nn
    from torchvision import models as tv

    if arch == "resnet50":
        m = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        m = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif arch == "densenet121":
        m = tv.densenet121(weights=tv.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture '{arch}'. Choose from {ARCHS}.")
    return m
