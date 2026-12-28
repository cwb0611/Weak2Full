"""Train the VGG16 classifier for SR-CAM."""

# The implementation will be open-sourced upon acceptance of the paper.

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn

    from .multi_scale_patch_dataset import MultiScalePatchDataset


def train(
    classifier: nn.Module,
    multi_scale_patch_dataset: MultiScalePatchDataset,
    optimizer,
    loss_fn,
    device,
):
    """Train the VGG16 classifier on the multi-scale patch dataset."""
    raise NotImplementedError("SR-CAM classifier training is pending release.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Inspect the VGG16 classifier used by SR-CAM.",
        epilog="This interface does not run training.",
    )
    parser.add_argument(
        "--num-classes", type=int, default=2, help="Number of patch classes"
    )
    parser.add_argument(
        "--show-model", action="store_true", help="Print the model structure"
    )
    args = parser.parse_args(argv)
    if not args.show_model:
        parser.print_help()
        return
    if args.num_classes < 1:
        parser.error("The number of classes must be positive.")

    if __package__:
        from .model.vgg16 import build_vgg16
    else:
        from model.vgg16 import build_vgg16

    model = build_vgg16(num_classes=args.num_classes)
    model.train()
    print(model)


if __name__ == "__main__":
    main()
