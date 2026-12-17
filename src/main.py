from argparse import ArgumentParser
from pprint import pprint

from .truth import set_seed
from .model_presets import config_conv2_onehead, ModelSpec, build_model
from .training import train_kfolds
from .model_blocks import ConvModelFramework


def main(max_workers: int = 5):
    set_seed()

    config: ModelSpec = config_conv2_onehead(f1=32, k1=4, f2=128, k2=4, h=32)
    model: ConvModelFramework = build_model(config)

    results = train_kfolds(
        model=model,
        checkpoint_path="data/r255x_conv2_eval/r255x-conv2-alpha0.pt",
        alpha=0.00,
        max_workers=max_workers,
    )
    pprint(results)


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Train the R255X CNN across validation folds.",
        epilog="Set CNN_DEVICE=cpu to override automatic device selection.",
    )
    parser.add_argument(
        "--max-workers", type=int, default=5,
        help="Maximum concurrent folds. Use 1 to train in the main process.",
    )
    main(max_workers=parser.parse_args().max_workers)
