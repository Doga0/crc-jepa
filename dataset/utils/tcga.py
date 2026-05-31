from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from torch.utils.data import Dataset, DataLoader

from training.transforms import build_ssl_transform


IMG_EXTENSIONS = {
    ".jpg", ".jpeg", ".png"
}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMG_EXTENSIONS


def parse_tcga_patient_id(slide_folder_name: str) -> str:
    """
    Example:
        TCGA-50-5936-01A-01-TS1.74b6b1e9-fda1-4e36-ad25-36048cf168b4

    Patient ID:
        TCGA-50-5936

    This is safer than splitting by slide only, because a patient may have
    multiple slides.
    """

    parts = slide_folder_name.split("-")

    if len(parts) >= 3 and parts[0] == "TCGA":
        return "-".join(parts[:3])

    # fallback for non-standard folder names
    return slide_folder_name


def scan_tcga_patch_folder(
    root_dir: str | Path,
) -> List[Dict[str, str]]:
    """
    Scans TCGA patch root.

    Expected structure:
        root_dir/
            slide_folder_1/
                patch_1.png
                patch_2.png
            slide_folder_2/
                patch_1.png
                ...

    Returns:
        records: List of dicts with image_path, slide_id, patient_id.
    """

    root_dir = Path(root_dir)

    if not root_dir.exists():
        raise FileNotFoundError(f"TCGA patch root not found: {root_dir}")

    records: List[Dict[str, str]] = []

    slide_dirs = sorted([p for p in root_dir.iterdir() if p.is_dir()])

    if len(slide_dirs) == 0:
        raise RuntimeError(f"No slide folders found inside: {root_dir}")

    for slide_dir in slide_dirs:
        slide_id = slide_dir.name
        patient_id = parse_tcga_patient_id(slide_id)

        image_paths = sorted(
            [p for p in slide_dir.rglob("*") if p.is_file() and is_image_file(p)]
        )

        for image_path in image_paths:
            records.append(
                {
                    "image_path": str(image_path),
                    "slide_id": slide_id,
                    "patient_id": patient_id,
                }
            )

    if len(records) == 0:
        raise RuntimeError(f"No image patches found inside: {root_dir}")

    return records


def make_group_split(
    records: List[Dict[str, str]],
    val_ratio: float = 0.1,
    seed: int = 0,
    group_level: str = "patient",
) -> Dict[str, List[str]]:
    """
    Creates deterministic group-level train/validation split.

    group_level:
        "patient" -> all patches from same patient stay together.
        "slide"   -> all patches from same slide folder stay together.

    Recommended:
        group_level="patient"
    """

    if group_level not in {"patient", "slide"}:
        raise ValueError("group_level must be either 'patient' or 'slide'")

    group_key = "patient_id" if group_level == "patient" else "slide_id"

    groups = sorted(set(r[group_key] for r in records))

    rng = random.Random(seed)
    rng.shuffle(groups)

    n_val = int(round(len(groups) * val_ratio))
    n_val = max(1, n_val) if len(groups) > 1 else 0

    val_groups = set(groups[:n_val])
    train_groups = set(groups[n_val:])

    return {
        "train": sorted(train_groups),
        "val": sorted(val_groups),
        "group_level": group_level,
        "seed": seed,
        "val_ratio": val_ratio,
    }


def load_or_create_split(
    records: List[Dict[str, str]],
    split_json: Optional[str | Path],
    val_ratio: float,
    seed: int,
    group_level: str,
) -> Dict[str, Any]:
    """
    Loads split from JSON if it exists.
    Otherwise creates and saves a new split.

    Saving the split is important for reproducibility.
    """

    if split_json is None:
        return make_group_split(
            records=records,
            val_ratio=val_ratio,
            seed=seed,
            group_level=group_level,
        )

    split_json = Path(split_json)

    if split_json.exists():
        with open(split_json, "r") as f:
            return json.load(f)

    split = make_group_split(
        records=records,
        val_ratio=val_ratio,
        seed=seed,
        group_level=group_level,
    )

    split_json.parent.mkdir(parents=True, exist_ok=True)

    with open(split_json, "w") as f:
        json.dump(split, f, indent=2)

    return split


class TCGACRCPatches(Dataset):
    """
    PyTorch Dataset for I-JEPA pretraining on TCGA CRC patches.

    This dataset ignores labels and returns transformed patch views.

    Output format is intentionally similar to your NCTCRCHE100K dataset:

        {
            "views": view,
            "index": idx,
            "path": image_path,
            "slide_id": slide_id,
            "patient_id": patient_id,
        }

    The extra metadata does not hurt training and is useful for debugging.
    """

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        transform: Optional[Callable] = None,
        val_ratio: float = 0.1,
        seed: int = 0,
        group_level: str = "patient",
        split_json: Optional[str | Path] = None,
    ) -> None:
        if split == "validation":
            split = "val"

        if split not in {"train", "val", "all"}:
            raise ValueError("split must be one of: 'train', 'val', 'validation', 'all'")

        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform

        all_records = scan_tcga_patch_folder(self.root_dir)

        if split == "all":
            self.records = all_records
        else:
            split_info = load_or_create_split(
                records=all_records,
                split_json=split_json,
                val_ratio=val_ratio,
                seed=seed,
                group_level=group_level,
            )

            group_level = split_info.get("group_level", group_level)
            group_key = "patient_id" if group_level == "patient" else "slide_id"

            allowed_groups = set(split_info[split])

            self.records = [
                r for r in all_records if r[group_key] in allowed_groups
            ]

        if len(self.records) == 0:
            raise RuntimeError(
                f"No TCGA patches found for split='{split}'. "
                f"Check root_dir, split_json, val_ratio, and group_level."
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        record = self.records[idx]

        image_path = record["image_path"]

        img = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            view = self.transform(img)
        else:
            view = img

        return {
            "views": view,
            "index": idx,
            "path": image_path,
            "slide_id": record["slide_id"],
            "patient_id": record["patient_id"],
        }

    def summary(self) -> Dict[str, int]:
        patients = set(r["patient_id"] for r in self.records)
        slides = set(r["slide_id"] for r in self.records)

        return {
            "num_patches": len(self.records),
            "num_patients": len(patients),
            "num_slides": len(slides),
        }