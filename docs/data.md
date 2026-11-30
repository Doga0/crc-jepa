# Data

## Datasets

Both datasets come from Kather et al. (Zenodo, [doi:10.5281/zenodo.1214456](https://doi.org/10.5281/zenodo.1214456)). The code loads them from the Hugging Face Hub mirror [`1aurent/NCT-CRC-HE`](https://huggingface.co/datasets/1aurent/NCT-CRC-HE), pinned to revision `97765ecb14bf11ce7bb8779a1097d187844a67cb`.

| Hugging Face split | Role in this project | Images | Notes |
|--------------------|----------------------|--------|-------|
| `NCT_CRC_HE_100K` | SSL pretraining, linear-probe training, fine-tuning training and validation | 100,000 | Macenko color-normalized, 224 × 224 px |
| `CRC_VAL_HE_7K` | External test set | 7,180 | 50 patients with no overlap with NCT-CRC-HE-100K |
| `NCT_CRC_HE_100K_NONORM` | Not used | 100,000 | Same images without color normalization |

### Classes

| Index | Code | Tissue |
|-------|------|--------|
| 0 | ADI  | Adipose tissue |
| 1 | BACK | Background |
| 2 | DEB  | Debris |
| 3 | LYM  | Lymphocytes |
| 4 | MUC  | Mucus |
| 5 | MUS  | Smooth muscle |
| 6 | NORM | Normal colon mucosa |
| 7 | STR  | Cancer-associated stroma |
| 8 | TUM  | Colorectal adenocarcinoma epithelium |

Class names are read from the dataset's `ClassLabel` feature, so the class order is the same in every run.

## Train / validation split

NCT-CRC-HE-100K is split once into **90,000 training** and **10,000 validation** images:

```yaml
data:
  nct_ssl_val_size: 10000
  nct_ssl_split_seed: 42
  nct_ssl_split_json: splits/nct_ssl_split.json
```

`dataset/crc_loader.py::load_or_create_nct_ssl_split` shuffles the indices `0..99,999` with `random.Random(42)`, takes the first 10,000 as validation and saves the result to `splits/nct_ssl_split.json`. If that file already exists, it is loaded instead. Every experiment points to the same file, so **SSL pretraining, linear probing, fine-tuning and the supervised baselines all use exactly the same split**.

The split depends only on the seed and the dataset size. Because the dataset revision is pinned, the same split is recreated on any machine.

> The validation split is a random patch-level split of NCT-CRC-HE-100K, not a patient-level split. Patches from the same patient can appear in both training and validation, which partly explains the near-perfect validation scores. CRC-VAL-HE-7K is the only patient-disjoint evaluation.

### Per-class counts

| Class | NCT validation split | CRC-VAL-HE-7K test |
|-------|----------------------|--------------------|
| ADI  | 1,115 | 1,338 |
| BACK | 1,018 |   847 |
| DEB  | 1,186 |   339 |
| LYM  | 1,152 |   634 |
| MUC  |   938 | 1,035 |
| MUS  | 1,352 |   592 |
| NORM |   848 |   741 |
| STR  |   963 |   421 |
| TUM  | 1,428 | 1,233 |

The test set is noticeably imbalanced (for example, DEB has 339 images and ADI has 1,338). This is why the class-balanced metrics (macro F1 and balanced accuracy) are reported alongside accuracy.

## Preprocessing and augmentation

All transforms are built by `training/transforms.py::build_ssl_transform`.

**Normalization.** On top of the dataset's Macenko normalization, every image is normalized with channel statistics computed on NCT-CRC-HE:

```
mean = [0.7008, 0.5384, 0.6916]
std  = [0.2350, 0.2774, 0.2128]
```

| Stage | Transform |
|-------|-----------|
| I-JEPA pretraining | `RandomResizedCrop(224, scale=(0.3, 1.0), ratio=(0.75, 1.33))`, horizontal and vertical flips |
| DINO pretraining | Multi-crop: 2 global crops at 224 px (scale 0.3–1.0) and 8 local crops at 96 px (scale 0.05–0.4), horizontal and vertical flips, Gaussian blur (p = 1.0 / 0.1 on the two global crops, p = 0.5 on local crops) |
| Fine-tuning I-JEPA, DINO, ResNet50 | `RandomResizedCrop(224, scale=(0.6, 1.0))`, horizontal and vertical flips |
| Supervised ViT training | `RandomResizedCrop(224, scale=(0.3, 1.0))`, horizontal and vertical flips |
| Validation, test, linear-probe features | `Resize(224)` → `CenterCrop(224)` (deterministic) |

Color jitter, grayscale and H&E stain jitter are implemented but **disabled** in every config.
