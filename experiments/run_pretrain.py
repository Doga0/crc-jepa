import argparse
import logging
import os
import pprint
import yaml

from training.pretrain import pretrain as app_main


def parse_args():
    parser = argparse.ArgumentParser(description="I-JEPA Pretraining")

    parser.add_argument(
        "--config",
        type=str,
        default="configs/pretrain.yaml",
        help="Path to yaml config"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="CUDA device id"
    )

    return parser.parse_args()


def run():
    args = parse_args()

    # -----------------------------
    # GPU
    # -----------------------------
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    # -----------------------------
    # Logging
    # -----------------------------
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )

    logger = logging.getLogger()

    # -----------------------------
    # Load config
    # -----------------------------
    logger.info(f"Loading config: {args.config}")

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    logger.info("Configuration:")
    pprint.pprint(cfg)

    # -----------------------------
    # Run pretraining
    # -----------------------------
    app_main(cfg)


if __name__ == "__main__":
    run()