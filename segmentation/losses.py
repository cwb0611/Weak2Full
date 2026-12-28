"""Loss terms for Cross-Center Robust Semi-Supervised Segmentation (CR-SSS)."""

# The implementation will be open-sourced upon acceptance of the paper.

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor, nn

if TYPE_CHECKING:
    from .model.cr_sss import CRSSSOutput


class CRSSSLoss(nn.Module):
    """Public interfaces for the loss terms in the CR-SSS objective."""

    def segmentation_loss(self, prediction: Tensor, pseudo_labels: Tensor) -> Tensor:
        """Standard segmentation loss (L_seg)."""
        raise NotImplementedError("L_seg is pending release.")

    def pixel_level_loss(self, features: Tensor, pseudo_labels: Tensor) -> Tensor:
        """Fine-grained pixel-level loss for boundary regions (L_pixel)."""
        raise NotImplementedError("L_pixel is pending release.")

    def patch_level_loss(self, features: Tensor, labels: Tensor) -> Tensor:
        """Coarse-grained patch-level loss for non-boundary regions (L_patch)."""
        raise NotImplementedError("L_patch is pending release.")

    def unsupervised_loss(self, unlabeled_output: CRSSSOutput) -> Tensor:
        """Unsupervised loss on the unlabeled subset (L_unsup)."""
        raise NotImplementedError("L_unsup is pending release.")

    def forward(
        self,
        labeled_output: CRSSSOutput,
        pseudo_labels: Tensor,
        unlabeled_output: CRSSSOutput,
    ) -> Tensor:
        """Return the total CR-SSS objective."""
        raise NotImplementedError("The CR-SSS objective is pending release.")
