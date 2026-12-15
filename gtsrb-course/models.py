"""LeNet and a small-input ResNet18 for 43-class traffic-sign classification."""

# The residual architecture is adapted from MindSpore Models' ResNet example.
# Copyright 2020-2021 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0. See LICENSE.

from mindspore import nn, ops
from mindspore.common.initializer import TruncatedNormal


class LeNet(nn.Cell):
    """LeNet-5 from the course CIFAR-10 example, with a 43-class head."""

    def __init__(self, num_classes):
        super().__init__()
        self.layers = nn.SequentialCell([
            nn.Conv2d(3, 6, 5, pad_mode="same", weight_init=TruncatedNormal(0.02)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, 5, pad_mode="same", weight_init=TruncatedNormal(0.02)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Dense(16 * 8 * 8, 120, weight_init=TruncatedNormal(0.02)),
            nn.ReLU(),
            nn.Dense(120, 84, weight_init=TruncatedNormal(0.02)),
            nn.ReLU(),
            nn.Dense(84, num_classes, weight_init=TruncatedNormal(0.02)),
        ])

    def construct(self, image):
        return self.layers(image)


class BasicBlock(nn.Cell):
    """Two convolutions with a projection when the shortcut shape changes."""

    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, pad_mode="pad", padding=1,
            weight_init="he_normal",
        )
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, pad_mode="pad", padding=1, weight_init="he_normal",
        )
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.SequentialCell([
                nn.Conv2d(
                    in_channels, out_channels, 1, stride=stride, pad_mode="valid",
                    weight_init="he_normal",
                ),
                nn.BatchNorm2d(out_channels),
            ])

    def construct(self, image):
        features = self.relu(self.norm1(self.conv1(image)))
        features = self.norm2(self.conv2(features))
        return self.relu(features + self.shortcut(image))


class ResNet18(nn.Cell):
    """Four residual stages with two blocks each and a stride-one stem."""

    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.SequentialCell([
            nn.Conv2d(3, 64, 3, pad_mode="pad", padding=1, weight_init="he_normal"),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            BasicBlock(64, 64, 1),
            BasicBlock(64, 64, 1),
            BasicBlock(64, 128, 2),
            BasicBlock(128, 128, 1),
            BasicBlock(128, 256, 2),
            BasicBlock(256, 256, 1),
            BasicBlock(256, 512, 2),
            BasicBlock(512, 512, 1),
        ])
        self.pool = ops.ReduceMean()
        self.classifier = nn.Dense(512, num_classes)

    def construct(self, image):
        return self.classifier(self.pool(self.features(image), (2, 3)))

