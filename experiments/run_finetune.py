"""Entry point for supervised fine-tuning (I-JEPA, DINO, ResNet50 or supervised ViT).

Example (run from the repository root):
    python experiments/run_finetune.py --config configs/config_dino_finetune.yaml
"""

import argparse
import logging
import os
import pprint
import sys
from pathlib import Path

import yaml


THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[1]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained encoder or train a supervised baseline")

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to fine-tuning config (absolute or relative to the repository root)",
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
        choices=["jepa", "dino", "resnet50", "vit"],
        default=None,
        help="Model type. If not given, reads meta.method from config.",
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional pretrained checkpoint path override (finetune.checkpoint)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed override. If not given, reads meta.seed from config.",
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

    if not config_path.is_absolute() and not config_path.exists():
        config_path = REPO_ROOT / config_path

    logger.info(f"Loading config: {config_path}")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    cfg.setdefault("meta", {})

    if args.method is not None:
        cfg["meta"]["method"] = args.method

    if args.checkpoint is not None:
        cfg.setdefault("finetune", {})
        cfg["finetune"]["checkpoint"] = args.checkpoint

    if args.seed is not None:
        cfg["meta"]["seed"] = args.seed

    logger.info("Fine-tuning configuration:")
    pprint.pprint(cfg)

    from training.reproducibility import set_seed

    set_seed(
        seed=cfg["meta"].get("seed", 42),
        deterministic=cfg["meta"].get("deterministic", False),
    )

    from training.finetune import finetune

    finetune(cfg)


if __name__ == "__main__":
    run()
