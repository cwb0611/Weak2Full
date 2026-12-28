"""Scale-Robust Class Activation Mapping (SR-CAM)."""

# The implementation will be open-sourced upon acceptance of the paper.

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Sequence

if TYPE_CHECKING:
    from torch import Tensor, nn


class ImageLevelCAMs(NamedTuple):
    """Image-level CAMs at both patch scales and the fused Scale-Robust CAM."""

    image_level_cam_2: Tensor
    image_level_cam_4: Tensor
    sr_cam: Tensor


class SRCAM:
    """SR-CAM interface for a VGG16 classifier trained on multi-scale patches."""

    def __init__(self, classifier: nn.Module):
        self.classifier = classifier

    def context_level_weights(self, gradients: Tensor) -> Tensor:
        """Return context-level weights for a convolutional layer."""
        raise NotImplementedError("SR-CAM context-level weights are pending release.")

    def sequential_denoising(self, activation_maps: Sequence[Tensor]) -> Sequence[Tensor]:
        """Return denoised activation maps (DAMs)."""
        raise NotImplementedError("SR-CAM sequential denoising is pending release.")

    def patch_level_cam(self, patch: Tensor) -> Tensor:
        """Return a patch-level class activation map."""
        raise NotImplementedError("Patch-level CAM generation is pending release.")

    def generate(self, image: Tensor, patch_level_annotations: Tensor) -> ImageLevelCAMs:
        """Return the two image-level CAMs and SR-CAM for SAM-PRF."""
        raise NotImplementedError("SR-CAM generation is pending release.")
