"""Seeding helpers shared by the pretraining and fine-tuning entry points."""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seeds Python, NumPy and PyTorch (CPU and CUDA) random number generators.

    DataLoader workers derive their seeds from the PyTorch global generator,
    so seeding here also makes shuffling and per-worker augmentation
    reproducible for a fixed ``num_workers``.

    Args:
        seed: Global random seed.
        deterministic: If True, forces deterministic cuDNN kernels and disables
            cuDNN autotuning. This gives bit-for-bit repeatable runs on the same
            hardware/software stack at the cost of speed. If False, cuDNN
            autotuning is enabled (faster, but GPU results can vary slightly
            between runs).
    """

    seed = int(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Required by cuBLAS for deterministic matmuls on CUDA >= 10.2.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    logger.info(f"Random seed set to {seed} | deterministic={deterministic}")
