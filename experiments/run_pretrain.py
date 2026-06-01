import argparse
import logging
import os
import pprint
import yaml
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="SSL Pretraining")

    parser.add_argument(
        "--config",
        type=str,
        default="configs/pretrain.yaml",
        help="Path to yaml config",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="CUDA device id",
    )

    parser.add_argument(
        "--method",
        type=str,
        default=None,
        choices=["jepa", "dino"],
        help="Pretraining method. If not given, reads meta.method from config.",
    )

    return parser.parse_args()


def run():
    args = parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    logger = logging.getLogger()

    config_path = Path(args.config)

    logger.info(f"Loading config: {config_path}")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    method = args.method or cfg.get("meta", {}).get("method", "jepa")
    method = method.lower()

    cfg.setdefault("meta", {})
    cfg["meta"]["method"] = method

    logger.info(f"Pretraining method: {method}")
    logger.info("Configuration:")
    pprint.pprint(cfg)

    if method == "jepa":
        from training.pretrain_jepa import pretrain as app_main

    elif method == "dino":
        from training.pretrain_dino import pretrain as app_main

    else:
        raise ValueError(f"Unknown pretraining method: {method}")

    app_main(cfg)


if __name__ == "__main__":
    run()