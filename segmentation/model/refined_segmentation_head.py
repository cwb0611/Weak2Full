"""Refined segmentation head of CR-SSS."""

# The implementation will be open-sourced upon acceptance of the paper.

from torch import Tensor, nn


class RefinedSegmentationHead(nn.Module):
    """Interface for the additional segmentation head attached to TinyUNet."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, features: Tensor) -> Tensor:
        """Return the refined segmentation prediction."""
        raise NotImplementedError("The refined segmentation head is pending release.")
