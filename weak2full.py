"""Weak2Full interfaces corresponding to the four modules in Fig. 1c."""

# The implementation will be open-sourced upon acceptance of the paper.

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

    from annotation.patch_wap import PatchWAP
    from classification.sr_cam import SRCAM
    from pseudo_label.sam_prf import SAMPRF
    from segmentation.model.cr_sss import CRSSS


@dataclass
class Weak2Full:
    """References to the four Weak2Full modules, without the training pipeline."""

    patch_wap: PatchWAP
    sr_cam: SRCAM
    sam_prf: SAMPRF
    cr_sss: CRSSS

    def predict(self, images: Tensor) -> Tensor:
        """The image-only inference interface of CR-SSS."""
        return self.cr_sss.predict(images)
