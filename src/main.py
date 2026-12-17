from pprint import pprint

from .truth import set_seed
from .model_presets import config_conv2_onehead, ModelSpec, build_model
from .training import train_kfolds
from .model_blocks import ConvModelFramework


def main():
    set_seed()

    config: ModelSpec = config_conv2_onehead(f1=32, k1=4, f2=128, k2=4, h=32)
    model: ConvModelFramework = build_model(config)

    results = train_kfolds(
        model=model,
        checkpoint_path="data/conv2-f1-32-k1-4-f2-128-k2-4-h-32-e198k.pt",
        alpha=0.25
    )
    pprint(results)


if __name__ == "__main__":
    main()
