"""Patch-based Weak Annotation Platform (Patch-WAP)."""

# The implementation will be open-sourced upon acceptance of the paper.

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from torch import Tensor


class PatchWAP:
    """Interface to the annotation platform for images and volumetric slices."""

    def pre_annotation(self, images: Tensor) -> Tensor:
        """Return preliminary patch-level annotations for review."""
        raise NotImplementedError("Patch-WAP pre-annotation is pending release.")

    def annotate(self, image: Tensor, selected_patches: Sequence[int]) -> Tensor:
        """Represent lesion-containing patches on the 4 × 4 annotation grid."""
        raise NotImplementedError("Patch-WAP annotation is pending release.")

    def post_processing(self, patch_level_annotations: Tensor) -> Tensor:
        """Return the reviewed patch-level weak annotations."""
        raise NotImplementedError("Patch-WAP post-processing is pending release.")
