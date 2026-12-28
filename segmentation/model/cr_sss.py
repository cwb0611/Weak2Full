"""Cross-Center Robust Semi-Supervised Segmentation (CR-SSS)."""

# The implementation will be open-sourced upon acceptance of the paper.

from typing import NamedTuple

from torch import Tensor, nn

from .refined_segmentation_head import RefinedSegmentationHead
from .tinyunet import TinyUNet


class CRSSSOutput(NamedTuple):
    """Original and refined predictions (p^o, p^r) and features for metric learning."""

    original_prediction: Tensor
    refined_prediction: Tensor
    features: Tensor


class CRSSS(nn.Module):
    """CR-SSS with the original TinyUNet head and a refined segmentation head."""

    def __init__(self, in_channels: int = 3, num_classes: int = 1):
        super().__init__()
        self.backbone = TinyUNet(in_channels=in_channels, num_classes=num_classes)
        self.refined_segmentation_head = RefinedSegmentationHead(num_classes)

    def forward(self, images: Tensor) -> CRSSSOutput:
        """Describe the training outputs for labeled and unlabeled images."""
        raise NotImplementedError("The CR-SSS forward pass is pending release.")

    def predict(self, images: Tensor) -> Tensor:
        """Return segmentation masks from images without manual prompts."""
        raise NotImplementedError("CR-SSS prediction is pending release.")
