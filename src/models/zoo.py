"""Model factory: a plain CNN trained from scratch and timm models with ImageNet weights."""

from __future__ import annotations

import timm
import torch.nn as nn


class ScratchCNN(nn.Module):
    """`depth` blocks of (conv-BN-ReLU) x2 + max-pool, then global pooling and a linear head."""

    def __init__(self, depth: int = 4, width: int = 32, num_classes: int = 38, drop: float = 0.3):
        super().__init__()
        layers, c_in = [], 3
        for i in range(depth):
            c = width * 2 ** i
            for _ in range(2):
                layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                           nn.ReLU(inplace=True)]
                c_in = c
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(drop),
                                  nn.Linear(c_in, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def create(name: str, pretrained: bool = True, num_classes: int = 38, depth: int = 4) -> nn.Module:
    if name == "scratch":
        return ScratchCNN(depth, num_classes=num_classes)
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
