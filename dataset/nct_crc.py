from __future__ import annotations

from typing import Any, Callable, Optional, Dict

import torch
from torch.utils.data import Dataset, DataLoader

from datasets import load_dataset
from PIL import Image

from training.transforms import build_ssl_transform



class NCTCRCHE100K(Dataset):
    """
    PyTorch Dataset for I-JEPA pretraining on NCTCRCHE100K.

    This dataset returns transformed views of histopathology patches.
    Compatible with single-view JEPA or multi-view (if transform returns list).
    """

    def __init__(
        self,
        split: str = "train",
        transform: Optional[Callable] = None,
        cache_dir: Optional[str] = None,
        image_column: str = "image",
        download_mode: str = "reuse_dataset_if_exists",
    ) -> None:
        """
        Args:
            split: dataset split (train/validation/test if available)
            transform: augmentation pipeline (YOU already have this)
            cache_dir: HF cache directory
            image_column: column name containing PIL images
            download_mode: HF dataset download mode
        """

        self.dataset = load_dataset(
            "DykeF/NCTCRCHE100K",
            split=split,
            cache_dir=cache_dir,
            download_mode=download_mode,
        )

        self.transform = transform
        self.image_column = image_column

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.dataset[idx]

        img = sample[self.image_column]

        # Ensure PIL image
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)

        # Apply SSL transform (IMPORTANT: already provided by you)
        if self.transform is not None:
            view = self.transform(img)
        else:
            view = img

        return {
            "views": view,   # can be Tensor or List[Tensor] (DINO-style)
            "index": idx,
        }
    
def make_nct_crc(
    args,
    collator,
    num_workers: int = 8,
    pin_mem: bool = True,
):
    """
    Build dataloaders for:
    - NCT-CRC-HE 100K (training / SSL pretraining)
    - CRC-VAL-HE-7K (evaluation / linear probe)

    Returns:
        train_loader, eval_loader
    """

    # -----------------------------
    # TRANSFORMS
    # -----------------------------
    train_transform = build_ssl_transform(args, mode="jepa")
    eval_transform = build_ssl_transform(args, mode="eval")

    # -----------------------------
    # TRAIN DATA (100K)
    # -----------------------------
    train_dataset = NCTCRCHE100K(
        split="train",
        transform=train_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args["data"]["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=True,
        collate_fn=collator
    )

    # -----------------------------
    # EVAL DATA (7K)
    # -----------------------------
    eval_dataset = load_dataset(
        "1aurent/NCT-CRC-HE",
        split="CRC_VAL_HE_7K"
    )

    # Wrap eval dataset with transform
    class EvalWrapper:
        def __init__(self, hf_dataset, transform):
            self.ds = hf_dataset
            self.transform = transform

        def __len__(self):
            return len(self.ds)

        def __getitem__(self, idx):
            sample = self.ds[idx]

            img = sample["image"]
            label = sample.get("label", -1)

            img = self.transform(img)

            return {
                "image": img,
                "label": label
            }

    eval_dataset = EvalWrapper(eval_dataset, eval_transform)

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args["data"]["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    return train_loader, eval_loader