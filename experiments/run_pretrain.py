"""Entry point for self-supervised pretraining (I-JEPA or DINO).

Example (run from the repository root):
    python experiments/run_pretrain.py --config configs/config_jepa_pretrain.yaml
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
    parser = argparse.ArgumentParser(description="SSL Pretraining")

    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to yaml config (absolute or relative to the repository root)",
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

    method = args.method or cfg.get("meta", {}).get("method", "jepa")
    method = method.lower()

    cfg.setdefault("meta", {})
    cfg["meta"]["method"] = method

    if args.seed is not None:
        cfg["meta"]["seed"] = args.seed

    logger.info(f"Pretraining method: {method}")
    logger.info("Configuration:")
    pprint.pprint(cfg)

    from training.reproducibility import set_seed

    set_seed(
        seed=cfg["meta"].get("seed", 0),
        deterministic=cfg["meta"].get("deterministic", False),
    )

    if method == "jepa":
        from training.pretrain_jepa import pretrain as app_main

    elif method == "dino":
        from training.pretrain_dino import pretrain as app_main

    else:
        raise ValueError(f"Unknown pretraining method: {method}")

    app_main(cfg)


if __name__ == "__main__":
    run()
