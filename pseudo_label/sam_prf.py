"""SAM-based Pseudo-Label Refinement and Filtering (SAM-PRF)."""

# The implementation will be open-sourced upon acceptance of the paper.

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Sequence

if TYPE_CHECKING:
    from torch import Tensor, nn
    from torch.utils.data import Dataset

    from classification.sr_cam import ImageLevelCAMs


class SAMRefinement(NamedTuple):
    """SAM predictions for the original and perturbed box prompts."""

    preliminary_pseudo_label: Tensor
    perturbed_prediction: Tensor


class SemiSupervisedDataset(NamedTuple):
    """D_l contains image and pseudo-label pairs. D_u contains unlabeled images."""

    labeled_subset: Dataset
    unlabeled_subset: Dataset


class SAMPRF:
    """The SAM-PRF interface for creating the semi-supervised dataset."""

    def __init__(self, sam: nn.Module):
        self.sam = sam

    def refine(self, image: Tensor, sr_cam: Tensor) -> SAMRefinement:
        """Return preliminary pseudo-labels and perturbed SAM predictions."""
        raise NotImplementedError("SAM-based pseudo-label refinement is pending release.")

    def score_cam(self, cams: ImageLevelCAMs) -> Tensor:
        """Return the cross-scale similarity score (score_cam)."""
        raise NotImplementedError("The CAM similarity score is pending release.")

    def score_sam(self, predictions: SAMRefinement) -> Tensor:
        """Return the SAM prediction similarity score (score_sam)."""
        raise NotImplementedError("The SAM similarity score is pending release.")

    def filter_pseudo_labels(
        self,
        images: Dataset,
        cams: Sequence[ImageLevelCAMs],
        predictions: Sequence[SAMRefinement],
    ) -> SemiSupervisedDataset:
        """Return the labeled and unlabeled subsets of the full training set."""
        raise NotImplementedError("SAM-PRF filtering is pending release.")
