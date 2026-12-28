"""Train CR-SSS on the semi-supervised dataset provided by SAM-PRF."""

# The implementation will be open-sourced upon acceptance of the paper.

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pseudo_label.sam_prf import SemiSupervisedDataset

    from .losses import CRSSSLoss
    from .model.cr_sss import CRSSS


def train(
    model: CRSSS,
    dataset: SemiSupervisedDataset,
    optimizer,
    loss_fn: CRSSSLoss,
    device,
):
    """Train CR-SSS with the labeled and unlabeled subsets."""
    raise NotImplementedError("CR-SSS training is pending release.")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Inspect the CR-SSS interface and its TinyUNet backbone.",
        epilog="This interface does not run training.",
    )
    parser.add_argument("--in-channels", type=int, default=3, help="Input image channels")
    parser.add_argument(
        "--num-classes", type=int, default=1, help="Output mask channels"
    )
    parser.add_argument(
        "--show-model", action="store_true", help="Print the model structure"
    )
    args = parser.parse_args(argv)
    if not args.show_model:
        parser.print_help()
        return
    if args.in_channels < 1 or args.num_classes < 1:
        parser.error("Channel counts must be positive.")

    if __package__:
        from .model.cr_sss import CRSSS
    else:
        from model.cr_sss import CRSSS

    model = CRSSS(in_channels=args.in_channels, num_classes=args.num_classes)
    model.train()
    print(model)


if __name__ == "__main__":
    main()
