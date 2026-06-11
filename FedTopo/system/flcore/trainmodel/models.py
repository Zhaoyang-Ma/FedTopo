import torch
import torchvision
from torch import nn

# Custom MobileNetV2 (used by the mobilenet_v2(...) expressions in the model family).
from flcore.trainmodel.mobilenet_v2 import *


class BaseHeadSplit(nn.Module):
    """Split a heterogeneous backbone into base (feature extractor) + head (homogeneous head).

    The backbone's original classification head is replaced by AdaptiveAvgPool1d(feature_dim)
    so that every heterogeneous backbone outputs a unified feature z = base(x) of dimension d
    (default 512 in the paper), followed by a Linear(d, num_classes) local head.
    """

    def __init__(self, args, cid=0, feature_dim=None, is_global=False):
        super().__init__()
        if feature_dim is None:
            feature_dim = args.feature_dim

        if is_global:
            self.base = eval(args.global_model)
        else:
            self.base = eval(args.models[cid % len(args.models)])

        # Replace the backbone's existing head with adaptive average pooling to unify dims.
        if hasattr(self.base, 'heads'):
            self.base.heads = nn.AdaptiveAvgPool1d(feature_dim)
        elif hasattr(self.base, 'head'):
            self.base.head = nn.AdaptiveAvgPool1d(feature_dim)
        elif hasattr(self.base, 'fc'):
            self.base.fc = nn.AdaptiveAvgPool1d(feature_dim)
        elif hasattr(self.base, 'classifier'):
            self.base.classifier = nn.AdaptiveAvgPool1d(feature_dim)
        else:
            raise ValueError('The base model does not have a classification head.')

        # Homogeneous linear classification head.
        self.head = nn.Linear(feature_dim, args.num_classes)

    def forward(self, x):
        out = self.base(x)
        out = self.head(out)
        return out


class FedAvgCNN(nn.Module):
    """Lightweight CNN backbone (the CNN in the heterogeneous model pool). `dim` depends on
    the input image size: 1600 for 32x32 images, 10816 for 64x64 images (Tiny-ImageNet)."""

    def __init__(self, in_features=1, num_classes=10, dim=1024):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_features, 32, kernel_size=5, padding=0, stride=1, bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=5, padding=0, stride=1, bias=True),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2)),
        )
        self.fc1 = nn.Sequential(
            nn.Linear(dim, 512),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = torch.flatten(out, 1)
        out = self.fc1(out)
        out = self.fc(out)
        return out
