from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader, Subset
import torch

from training.transforms import build_ssl_transform


def load_hf_split(data_cfg: Dict[str, Any], dataset_key: str, split_key: str, revision_key: str,
                  default_split: str):
    """
    Loads one split of a Hugging Face dataset described in the ``data`` config.

    ``data.<revision_key>`` (optional) pins the dataset to an exact Hub commit so
    that the sample order -- and therefore the seeded train/val split -- cannot
    change if the dataset repository is updated.
    """

    return load_dataset(
        data_cfg.get(dataset_key, "1aurent/NCT-CRC-HE"),
        split=data_cfg.get(split_key, default_split),
        revision=data_cfg.get(revision_key, None),
        cache_dir=data_cfg.get("cache_dir", None),
    )


def dino_collate_fn(batch):
    """
    Collate function for DINO multi-crop training.

    Each dataset sample should return:
        {
            "views": [crop1, crop2, local1, ...],
            "index": idx,
        }

    Output:
        images: list of tensors
            [
                Tensor[B, C, H_global, W_global],
                Tensor[B, C, H_global, W_global],
                Tensor[B, C, H_local, W_local],
                ...
            ]
    """

    views = []

    for sample in batch:
        if isinstance(sample, dict):
            if "views" not in sample:
                raise KeyError(f"Expected key 'views', got keys: {list(sample.keys())}")
            sample_views = sample["views"]
        else:
            sample_views = sample

        if not isinstance(sample_views, (list, tuple)):
            raise TypeError(
                "DINO expects transform to return a list of crops. "
                "Use build_ssl_transform(args, mode='dino')."
            )

        views.append(sample_views)

    num_crops = len(views[0])

    for v in views:
        if len(v) != num_crops:
            raise ValueError("All samples must have the same number of DINO crops.")

    batch_crops = []

    for crop_id in range(num_crops):
        batch_crops.append(
            torch.stack([views[i][crop_id] for i in range(len(views))], dim=0)
        )

    return batch_crops


def ensure_pil_image(img: Any) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")

    return Image.fromarray(img).convert("RGB")


def make_random_indices(
    n: int,
    val_size: Optional[int] = None,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    indices = list(range(n))

    rng = random.Random(seed)
    rng.shuffle(indices)

    if val_size is None:
        val_size = int(round(n * val_ratio))

    val_size = max(1, min(val_size, n - 1))

    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    return train_indices, val_indices


def load_or_create_nct_ssl_split(
    n: int,
    split_json: str | Path,
    val_size: Optional[int] = 5000,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    split_json = Path(split_json)

    if split_json.exists():
        with open(split_json, "r") as f:
            return json.load(f)

    train_indices, val_indices = make_random_indices(
        n=n,
        val_size=val_size,
        val_ratio=val_ratio,
        seed=seed,
    )

    split = {
        "seed": seed,
        "val_size": val_size,
        "val_ratio": val_ratio,
        "train": train_indices,
        "val": val_indices,
    }

    split_json.parent.mkdir(parents=True, exist_ok=True)

    with open(split_json, "w") as f:
        json.dump(split, f)

    return split


def infer_class_names(hf_dataset, label_column: str = "label") -> List[str]:
    features = hf_dataset.features

    if label_column in features:
        feature = features[label_column]

        if hasattr(feature, "names") and feature.names is not None:
            return list(feature.names)

    labels = hf_dataset.unique(label_column)

    if len(labels) == 0:
        raise RuntimeError("Could not infer class names from dataset.")

    if isinstance(labels[0], str):
        return sorted(labels)

    return [str(x) for x in sorted(labels)]


class HFNCTSSLSubset(Dataset):
    """
    NCT-CRC-HE-100K subset for SSL I-JEPA training/validation.

    Labels are ignored.
    """

    def __init__(
        self,
        hf_dataset,
        indices: Sequence[int],
        transform: Optional[Callable] = None,
        image_column: str = "image",
    ) -> None:
        self.ds = hf_dataset
        self.indices = list(indices)
        self.transform = transform
        self.image_column = image_column

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        real_idx = self.indices[idx]
        sample = self.ds[real_idx]

        img = ensure_pil_image(sample[self.image_column])

        if self.transform is not None:
            view = self.transform(img)
        else:
            view = img

        return {
            "views": view,
            "index": real_idx,
        }


class HFLabeledImageDataset(Dataset):
    """
    Generic labeled Hugging Face image dataset.

    Used for:
        - NCT labeled train for linear probe
        - CRC-VAL-HE-7K test for linear probe
    """

    def __init__(
        self,
        hf_dataset,
        transform: Optional[Callable] = None,
        indices: Optional[Sequence[int]] = None,
        image_column: str = "image",
        label_column: str = "label",
        class_names: Optional[List[str]] = None,
    ) -> None:
        self.ds = hf_dataset
        self.transform = transform
        self.indices = None if indices is None else list(indices)
        self.image_column = image_column
        self.label_column = label_column

        if class_names is None:
            class_names = infer_class_names(hf_dataset, label_column)

        self.class_names = class_names
        self.class_to_idx = {name: i for i, name in enumerate(class_names)}

    def __len__(self) -> int:
        if self.indices is None:
            return len(self.ds)

        return len(self.indices)

    def _resolve_label(self, raw_label: Any) -> int:
        if isinstance(raw_label, str):
            return int(self.class_to_idx[raw_label])

        return int(raw_label)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        real_idx = idx if self.indices is None else self.indices[idx]
        sample = self.ds[real_idx]

        img = ensure_pil_image(sample[self.image_column])
        label = self._resolve_label(sample[self.label_column])

        if self.transform is not None:
            img = self.transform(img)

        return {
            "image": img,
            "label": label,
            "index": real_idx,
        }


def maybe_limit_indices(
    indices: Sequence[int],
    max_samples: Optional[int],
    seed: int = 42,
) -> List[int]:
    indices = list(indices)

    if max_samples is None or max_samples <= 0:
        return indices

    if len(indices) <= max_samples:
        return indices

    rng = random.Random(seed)
    rng.shuffle(indices)

    return indices[:max_samples]

def _resolve_ssl_method(args, method=None):
    """
    Resolves SSL method from explicit argument or config.
    """
    if method is None:
        method = args.get("method", "jepa")

    method = str(method).lower().strip()

    aliases = {
        "jepa": "jepa",
        "dino": "dino",
    }

    method = aliases.get(method, method)

    if method not in {"jepa", "dino"}:
        raise ValueError(
            f"Unsupported SSL method: {method}. "
            "Supported methods are: 'jepa', 'dino'."
        )

    return method

def _resolve_ssl_collate_fn(method, collator=None):
    """
    Resolves SSL collate function.
    """
    if method == "jepa":
        if collator is None:
            raise ValueError(
                "JEPA selected but collator is None. "
                "Pass JEPA collator to make_crc_ssl_and_probe_loaders(...)."
            )
        return collator

    if method == "dino":
        if collator is not None:
            return collator
        return dino_collate_fn

    raise ValueError(f"Unsupported SSL method: {method}")

def _build_ssl_transforms(args, method):
    """
    Builds method-specific SSL transforms.

    JEPA:
        train -> mode='jepa'
        val   -> mode='eval'

    DINO:
        train -> mode='dino'
        val   -> mode='dino'
    """
    if method == "jepa":
        ssl_train_transform = build_ssl_transform(args, mode="jepa")
        ssl_val_transform = build_ssl_transform(args, mode="eval")

    elif method == "dino":
        ssl_train_transform = build_ssl_transform(args, mode="dino")
        ssl_val_transform = build_ssl_transform(args, mode="dino")

    else:
        raise ValueError(f"Unsupported SSL method: {method}")

    probe_train_transform = build_ssl_transform(args, mode="eval")
    probe_test_transform = build_ssl_transform(args, mode="eval")

    return (
        ssl_train_transform,
        ssl_val_transform,
        probe_train_transform,
        probe_test_transform,
    )

def _maybe_limit_ssl_dataset(dataset, max_samples):
    """
    Optionally limits SSL train dataset size.

    This is useful for fair/debug comparisons.
    If max_samples is None, dataset is returned unchanged.
    """
    if max_samples is None:
        return dataset

    max_samples = int(max_samples)
    max_samples = min(max_samples, len(dataset))

    return Subset(dataset, list(range(max_samples)))

def make_crc_ssl_and_probe_loaders(
    args,
    collator=None,
    method=None,
    num_workers: int = 8,
    pin_mem: bool = True,
):
    """
    Unified JEPA / DINO dataloader builder.

    SSL train:      NCT-CRC-HE-100K train split (labels ignored)
    SSL validation: NCT-CRC-HE-100K held-out split (labels ignored)

    Linear probe:
        Train: NCT labeled train
        Test:  CRC-VAL-HE-7K

    Parameters
    ----------
    args:
        YAML config dictionary.

    collator:
        JEPA collator for method='jepa'.
        Optional for method='dino'. If None, dino_collate_fn is used.

    method:
        'jepa' or 'dino'.
        If None, it is read from config.

    num_workers:
        DataLoader worker count.

    pin_mem:
        DataLoader pin_memory flag.
    """

    # --------------------------------------------------
    # Method
    # --------------------------------------------------
    method = _resolve_ssl_method(args, method=method)

    ssl_collate_fn = _resolve_ssl_collate_fn(
        method=method,
        collator=collator,
    )

    # --------------------------------------------------
    # Transforms
    # --------------------------------------------------
    (
        ssl_train_transform,
        ssl_val_transform,
        probe_train_transform,
        probe_test_transform,
    ) = _build_ssl_transforms(args, method=method)

    batch_size = args["data"]["batch_size"]

    # --------------------------------------------------
    # NCT SSL split
    # --------------------------------------------------
    nct_full = load_hf_split(
        args["data"],
        dataset_key="nct_hf_dataset",
        split_key="nct_hf_split",
        revision_key="nct_hf_revision",
        default_split="NCT_CRC_HE_100K",
    )

    nct_ssl_split = load_or_create_nct_ssl_split(
        n=len(nct_full),
        split_json=args["data"].get(
            "nct_ssl_split_json",
            "splits/nct_ssl_split.json",
        ),
        val_size=args["data"].get("nct_ssl_val_size", 5000),
        val_ratio=args["data"].get("nct_ssl_val_ratio", 0.05),
        seed=args["data"].get("nct_ssl_split_seed", 42),
    )

    nct_ssl_train = HFNCTSSLSubset(
        hf_dataset=nct_full,
        indices=nct_ssl_split["train"],
        transform=ssl_train_transform,
    )

    nct_ssl_val = HFNCTSSLSubset(
        hf_dataset=nct_full,
        indices=nct_ssl_split["val"],
        transform=ssl_val_transform,
    )

    # --------------------------------------------------
    # Optional SSL train limit (debugging / quick runs)
    # --------------------------------------------------
    ssl_train_dataset = _maybe_limit_ssl_dataset(
        nct_ssl_train,
        max_samples=args["data"].get("max_nct_ssl_train_samples", None),
    )

    # --------------------------------------------------
    # SSL train loader
    # --------------------------------------------------
    ssl_train_loader = DataLoader(
        ssl_train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=True,
        collate_fn=ssl_collate_fn,
    )

    # --------------------------------------------------
    # SSL validation loader
    # --------------------------------------------------
    ssl_val_loader = DataLoader(
        nct_ssl_val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
        collate_fn=ssl_collate_fn,
    )

    # --------------------------------------------------
    # Linear probe datasets
    # --------------------------------------------------
    class_names = infer_class_names(
        nct_full,
        label_column=args["data"].get("label_column", "label"),
    )

    probe_train_source = args.get("linear_probe", {}).get(
        "train_source",
        "nct_ssl_train",
    )

    if probe_train_source == "all_nct_train":
        probe_train_indices = list(range(len(nct_full)))

    elif probe_train_source == "nct_ssl_train":
        probe_train_indices = list(nct_ssl_split["train"])

    else:
        raise ValueError(
            "linear_probe.train_source must be "
            "'nct_ssl_train' or 'all_nct_train'"
        )

    probe_train_indices = maybe_limit_indices(
        probe_train_indices,
        max_samples=args.get("linear_probe", {}).get("max_train_samples", None),
        seed=args.get("linear_probe", {}).get("seed", 42),
    )

    probe_train_dataset = HFLabeledImageDataset(
        hf_dataset=nct_full,
        transform=probe_train_transform,
        indices=probe_train_indices,
        image_column=args["data"].get("image_column", "image"),
        label_column=args["data"].get("label_column", "label"),
        class_names=class_names,
    )

    crc_val = load_hf_split(
        args["data"],
        dataset_key="crc_val_hf_dataset",
        split_key="crc_val_hf_split",
        revision_key="crc_val_hf_revision",
        default_split="CRC_VAL_HE_7K",
    )

    probe_test_dataset = HFLabeledImageDataset(
        hf_dataset=crc_val,
        transform=probe_test_transform,
        indices=None,
        image_column=args["data"].get("image_column", "image"),
        label_column=args["data"].get("label_column", "label"),
        class_names=class_names,
    )

    probe_batch_size = args.get("linear_probe", {}).get(
        "batch_size",
        batch_size,
    )

    probe_train_loader = DataLoader(
        probe_train_dataset,
        batch_size=probe_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    probe_test_loader = DataLoader(
        probe_test_dataset,
        batch_size=probe_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------
    summaries = {
        "method": method,
        "nct_ssl_train": len(nct_ssl_train),
        "nct_ssl_val": len(nct_ssl_val),
        "ssl_train_total": len(ssl_train_dataset),
        "probe_train": len(probe_train_dataset),
        "probe_test_crc_val": len(probe_test_dataset),
        "class_names": class_names,
    }

    return (
        ssl_train_loader,
        ssl_val_loader,
        probe_train_loader,
        probe_test_loader,
        class_names,
        summaries,
    )