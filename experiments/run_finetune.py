import argparse
import logging
import os
import pprint
import sys
from pathlib import Path

import yaml


THIS_FILE = Path(__file__).resolve()
CODES_DIR = THIS_FILE.parents[1]

if str(CODES_DIR) not in sys.path:
    sys.path.insert(0, str(CODES_DIR))


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune pretrained SSL encoder")

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to fine-tuning config",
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
        choices=["jepa", "dino", "resnet50"],
        default=None,
        help="Model type. If not given, reads meta.method from config.",
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path override",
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

    if not config_path.is_absolute():
        config_path = CODES_DIR / config_path

    logger.info(f"Loading config: {config_path}")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    if args.method is not None:
        cfg.setdefault("meta", {})
        cfg["meta"]["method"] = args.method

    if args.checkpoint is not None:
        cfg.setdefault("finetune", {})
        cfg["finetune"]["checkpoint"] = args.checkpoint

    logger.info("Fine-tuning configuration:")
    pprint.pprint(cfg)

    from training.finetune import finetune

    finetune(cfg)


if __name__ == "__main__":
    run()