"""VGG16 classifier for multi-scale patches in SR-CAM."""

from torch import nn
from torchvision.models import vgg16


def build_vgg16(num_classes: int = 2) -> nn.Module:
    """Return VGG16 with a standard classification head."""
    model = vgg16(weights=None)
    features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(features, num_classes)
    return model
