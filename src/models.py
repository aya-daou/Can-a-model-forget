"""Shared model definition. EVERY checkpoint in the project uses make_model().

CIFAR-style ResNet-18 for 28x28 inputs: torchvision ResNet-18 with a 3x3,
stride-1 first convolution and no max-pool (identical to Marco's test_resnet.py).
Why: the ImageNet stem (7x7 stride-2 conv + max-pool) shrinks a 28x28 image to
7x7 before the first residual block, throwing away most spatial detail.
"""
from torch import nn
from torchvision.models import resnet18

NUM_CLASSES = 9


def make_model(num_classes: int = NUM_CLASSES) -> nn.Module:
    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model
