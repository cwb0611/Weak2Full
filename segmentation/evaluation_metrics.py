"""Evaluation metrics for Weak2Full segmentation."""

# The implementation will be open-sourced upon acceptance of the paper.

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from torch import Tensor


class EvaluationMetrics(NamedTuple):
    """Segmentation metrics reported in the paper."""

    dice_similarity_coefficient: float
    jaccard: float
    sensitivity: float
    precision: float
    volume_similarity: float
    hausdorff_distance_95: float
    average_surface_distance: float


def compute_metrics(predictions: Tensor, ground_truth: Tensor) -> EvaluationMetrics:
    """Return DSC, Jaccard, sensitivity, precision, VS, HD95 and ASD."""
    raise NotImplementedError("The evaluation protocol is pending release.")
