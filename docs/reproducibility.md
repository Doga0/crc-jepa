# Reproducibility

## Environment

- Python 3.11 or newer
- Pinned packages: `requirements.txt` (PyTorch 2.11, torchvision 0.26, datasets 4.8.5, NumPy 2.4)
- One NVIDIA GPU with bfloat16 support. The reported runs used batch size 512, and I-JEPA pretraining peaked at about 45 GB of GPU memory. With less memory, lower `data.batch_size`, but expect results to differ.

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

The whole pipeline also runs on CPU (bfloat16 is turned off automatically), which is useful for debugging but far too slow for the full experiments.

## What is fixed

| Source of variation | How it is controlled |
|---------------------|----------------------|
| Dataset content and order | Hugging Face revision pinned with `data.nct_hf_revision` and `data.crc_val_hf_revision` (`97765ecb…`) |
| Train/val split | `random.Random(42)` permutation, saved to `splits/nct_ssl_split.json` and shared by every experiment |
| Python / NumPy / PyTorch RNGs | `training/reproducibility.py::set_seed(meta.seed)`, called by both entry points before any model or dataloader is built |
| DataLoader shuffling and worker augmentation | Derived from the seeded PyTorch global generator |
| I-JEPA masks | `MaskCollator` uses its own seeded `torch.Generator`, advanced once per batch |
| Hyperparameters | Everything is in `configs/`. Each pretraining run also writes the resolved config to `params-*.yaml`, and each fine-tuning checkpoint stores its config |

Seeds: pretraining uses `meta.seed: 0`, and fine-tuning and the supervised baselines use `meta.seed: 42`. Use `--seed` to override on the command line.

## Determinism

By default (`meta.deterministic: false`), cuDNN autotuning is enabled for speed. Runs are then statistically reproducible but not bit-for-bit identical on GPU.

Set `meta.deterministic: true` for bit-for-bit repeatability on the same hardware and software stack. This:

- sets `torch.backends.cudnn.deterministic = True` and `benchmark = False`
- calls `torch.use_deterministic_algorithms(True, warn_only=True)`
- sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`

Training is noticeably slower in this mode. Results can still differ across GPU models, driver/CUDA versions and `num_workers` settings.

A CPU smoke test (two runs with the same seed on a small synthetic dataset) produced identical per-epoch metrics.

## Running from a clean machine

```bash
git clone https://github.com/Doga0/crc-jepa.git && cd crc-jepa
pip install -r requirements.txt
bash scripts/reproduce.sh
```

All relative paths in the configs (`logs/…`, `splits/…`) are resolved against the current working directory, so run every command from the repository root. `scripts/reproduce.sh` changes into the root automatically.

Expected outputs and where the reported numbers come from:

| Reported number | Where it comes from |
|-----------------|---------------------|
| Linear-probe tables | `logs/pretrain_<method>/linear_probe_artifacts/<tag>-*.json` (the probe runs every 10 epochs; `-best` is the probe with the highest macro F1) |
| Fine-tuning tables | `logs/finetune_<method>/finetune_artifacts/<tag>-best-val.json` (the epoch with the best validation macro F1) |
| Train-split rows | The matching epoch row in `logs/finetune_<method>/<tag>-finetune.csv` |

## Differences between the report and the configs

The committed configs match the training logs of the runs behind the reported numbers. A few statements in the report text describe a different setup. When you reproduce the results, **follow the configs**:

| Topic | Report text | Configs and training logs |
|-------|-------------|---------------------------|
| SSL pretraining length | 200 epochs | 300 epochs (`optimization.epochs`); linear probes every 10 epochs |
| I-JEPA / DINO fine-tuning | 30 epochs, batch size 128 | Up to 50 epochs with early stopping (patience 10), batch size 512. I-JEPA ran all 50 epochs (best validation epoch 48). DINO stopped at epoch 33 (best epoch 23) |
| ResNet50 baseline | ImageNet-pretrained, 30 epochs | Random initialization (`finetune.pretrained: false`), up to 300 epochs with patience 25. It stopped at epoch 232 (best epoch 207) |
| Supervised ViT | Trained from scratch | Matches: ViT-B/16 from scratch, up to 300 epochs, patience 25, learning rate 3e-4, weight decay 0.05 |
| Fine-tuning crop scale | 0.6–1.0 | 0.6–1.0 for I-JEPA, DINO and ResNet50; 0.3–1.0 for the supervised ViT (its config has an `augmentation.random_resized_crop` block) |
| DINO augmentation | Crops and flips | Also Gaussian blur (p = 1.0 / 0.1 on the two global crops, p = 0.5 on local crops). `MultiCropTransform` always applies it, even though `gaussian_blur.enabled` is `false` |

Other notes:

- Fine-tuning evaluates the test set every epoch, and the code saves a `best-test` checkpoint for monitoring. The reported numbers use **best-validation** selection.
- The NCT train/val split is at patch level, not patient level (see [data.md](data.md)), so validation scores are optimistic. CRC-VAL-HE-7K is the only patient-disjoint evaluation.
- Table 4 of the report (best model per class) has no row for TUM.

## Changes made for reproducibility

Compared with the original Colab workflow:

- Output and checkpoint paths changed from Google Drive (`/content/drive/...`) to repository-relative `logs/<run>/` folders.
- Added `set_seed` and seeded every entry point. Fine-tuning was not seeded before.
- Pinned the Hugging Face dataset revision.
- Added `requirements.txt` and `scripts/reproduce.sh`.
- `experiments/run_pretrain.py` now works when called from the repository root (previously it could not import the project packages).
- Removed the unused TCGA pretraining path. The data loader built TCGA datasets from a Google Drive folder even when `pretrain_dataset: nct`, so pretraining failed without that private data.
- Fixed a duplicate `finetune.epochs` key in the ViT config (300 vs. 100). The value used in the reported run, 300, is kept.
- The confusion-matrix plot now reads the CSVs produced by training instead of hard-coded matrices.
