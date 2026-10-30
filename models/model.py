"""
Car Damage Detection System - Deep Learning Model Architecture
Residual Convolutional Neural Network (CarDamageNet) optimized for damage classification and Grad-CAM localization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """
    Standard Residual Block with two 3x3 Conv layers, BatchNorm, ReLU,
    and a projection shortcut if dimensions change.
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        return self.relu(out)


class CarDamageNet(nn.Module):
    """
    CarDamageNet: Deep Residual Network for car damage classification.
    Classes:
      0: F_Breakage (Front Breakage - cracked headlamps, broken bumper/grille, front glass)
      1: F_Crushed  (Front Crushed - severe collision, crumpled hood, structural damage)
      2: F_Normal   (Front Normal - undamaged front)
      3: R_Breakage (Rear Breakage - broken taillights, cracked rear bumper/glass)
      4: R_Crushed  (Rear Crushed - crushed trunk, severe rear collision)
      5: R_Normal   (Rear Normal - undamaged rear)
    """
    CLASSES = [
        "F_Breakage",
        "F_Crushed",
        "F_Normal",
        "R_Breakage",
        "R_Crushed",
        "R_Normal"
    ]

    CLASS_LABELS = {
        "F_Breakage": "Front Breakage (Lights / Glass / Trim)",
        "F_Crushed": "Front Crushed (Heavy Collision / Hood)",
        "F_Normal": "Front Undamaged (Normal)",
        "R_Breakage": "Rear Breakage (Lights / Glass / Trim)",
        "R_Crushed": "Rear Crushed (Heavy Collision / Trunk)",
        "R_Normal": "Rear Undamaged (Normal)"
    }

    def __init__(self, num_classes: int = 6, in_channels: int = 3, dropout_rate: float = 0.35):
        super().__init__()
        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # Residual Stages
        self.stage1 = nn.Sequential(
            ResidualBlock(64, 64, stride=1),
            ResidualBlock(64, 64, stride=1)
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128, stride=1)
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(128, 256, stride=2),
            ResidualBlock(256, 256, stride=1)
        )
        self.stage4 = nn.Sequential(
            ResidualBlock(256, 512, stride=2),
            ResidualBlock(512, 512, stride=1)
        )

        # Head
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(512, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial feature map from the final stage for Grad-CAM."""
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.extract_features(x)
        pooled = self.gap(feat)
        flat = torch.flatten(pooled, 1)
        dropped = self.dropout(flat)
        logits = self.classifier(dropped)
        return logits


def get_model(num_classes: int = 6) -> CarDamageNet:
    return CarDamageNet(num_classes=num_classes)


if __name__ == "__main__":
    net = get_model()
    dummy = torch.randn(2, 3, 160, 160)
    out = net(dummy)
    print(f"CarDamageNet initialized. Output shape: {out.shape}")
    print(f"Total parameters: {sum(p.numel() for p in net.parameters()):,}")
