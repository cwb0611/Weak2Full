"""Multi-scale patch dataset for Scale-Robust Class Activation Mapping (SR-CAM)."""

# The implementation will be open-sourced upon acceptance of the paper.

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from torch import Tensor
    from torch.utils.data import Dataset


class MultiScalePatchDataset(NamedTuple):
    """The three subsets D_n of patches and their binary labels."""

    D_1: Dataset
    D_2: Dataset
    D_4: Dataset


def build_multi_scale_patch_dataset(
    images: Tensor, patch_level_annotations: Tensor
) -> MultiScalePatchDataset:
    """Construct the multi-scale patch dataset from Patch-WAP annotations."""
    raise NotImplementedError("Cross-scale label inheritance is pending release.")
