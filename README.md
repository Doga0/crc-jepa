# crc-jepa

**Self-supervised vs. supervised learning for colorectal cancer tissue classification.**

This repository contains the code for a controlled comparison of two self-supervised Vision Transformer methods, **I-JEPA** and **DINO**, against two fully supervised baselines, **ResNet50** and a **supervised Vision Transformer (ViT-B/16)**, on patch-level colorectal histopathology classification.

All models share the same data split, preprocessing and evaluation protocol:

- **Training / validation:** NCT-CRC-HE-100K (100,000 H&E patches, 224 × 224 px, 9 tissue classes), split into 90,000 training and 10,000 validation images with a fixed seed (42).
- **External test:** CRC-VAL-HE-7K (7,180 patches from 50 patients not seen in NCT-CRC-HE-100K).
- **Metrics:** accuracy, macro precision, macro recall, macro F1 and balanced accuracy.

The 9 classes are: adipose (ADI), background (BACK), debris (DEB), lymphocytes (LYM), mucus (MUC), smooth muscle (MUS), normal colon mucosa (NORM), cancer-associated stroma (STR) and colorectal adenocarcinoma epithelium (TUM).

## Key findings

- **Linear probe (frozen encoders):** DINO learns more linearly separable features than I-JEPA (0.799 vs. 0.772 accuracy, 0.768 vs. 0.727 macro F1).
- **Fine-tuning:** the supervised ViT reaches the highest external test **accuracy** (0.8263), but **DINO** gives the best **class-balanced** performance (macro F1 0.8004, balanced accuracy 0.8189).
- **Internal validation overestimates generalization:** every model reaches 0.98–1.00 on the NCT validation split but only 0.81–0.83 accuracy on CRC-VAL-HE-7K.
- **No single model wins every class:** ResNet50 is best for ADI, MUS and TUM, I-JEPA for BACK and NORM, and DINO for DEB, LYM, MUC and STR.

## Results

All test numbers are on the external **CRC-VAL-HE-7K** set.

### Linear probe (frozen encoder + linear classifier)

| Model  | Accuracy  | Macro F1  | Macro precision | Macro recall |
|--------|-----------|-----------|-----------------|--------------|
| I-JEPA | 0.772     | 0.727     | 0.739           | 0.732        |
| DINO   | **0.799** | **0.768** | **0.797**       | **0.784**    |

![Linear-probe confusion matrices of I-JEPA and DINO on CRC-VAL-HE-7K](docs/figures/linear_probe_confusion_matrices.png)

### Fine-tuning and supervised baselines

| Model              | Split | Accuracy   | Macro precision | Macro recall | Macro F1   | Balanced accuracy |
|--------------------|-------|------------|-----------------|--------------|------------|-------------------|
| I-JEPA             | Val   | 0.9802     | 0.9802          | 0.9797       | 0.9799     | 0.9797            |
|                    | Test  | 0.8120     | 0.7920          | 0.7997       | 0.7810     | 0.7997            |
| DINO               | Val   | 0.9997     | 0.9998          | 0.9997       | 0.9997     | 0.9997            |
|                    | Test  | 0.8213     | **0.8121**      | **0.8189**   | **0.8004** | **0.8189**        |
| ResNet50           | Val   | 0.9908     | 0.9906          | 0.9907       | 0.9907     | 0.9907            |
|                    | Test  | 0.8249     | 0.7972          | 0.8039       | 0.7931     | 0.8039            |
| Vision Transformer | Val   | 0.9984     | 0.9986          | 0.9982       | 0.9984     | 0.9982            |
|                    | Test  | **0.8263** | 0.8047          | 0.8155       | 0.7983     | 0.8155            |

Train-split numbers, per-class tables and the discussion are in [docs/results.md](docs/results.md).

## Installation

Python 3.11 or newer and a CUDA GPU are recommended (the reported runs used bfloat16 mixed precision and a batch size of 512).

```bash
git clone https://github.com/Doga0/crc-jepa.git
cd crc-jepa
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # add --extra-index-url https://download.pytorch.org/whl/cu128 for a CUDA build
```

The datasets are downloaded automatically from the Hugging Face Hub ([`1aurent/NCT-CRC-HE`](https://huggingface.co/datasets/1aurent/NCT-CRC-HE)) on first use, pinned to a fixed revision. No manual download is needed.

## Reproducing the experiments

Run all commands from the repository root. Each run writes checkpoints, CSV/JSON metrics and confusion matrices to `logs/<run_name>/`.

```bash
# Everything, in order: pretraining -> fine-tuning -> supervised baselines
bash scripts/reproduce.sh

# Or step by step
python experiments/run_pretrain.py --config configs/config_jepa_pretrain.yaml
python experiments/run_pretrain.py --config configs/config_dino_pretrain.yaml

python experiments/run_finetune.py --config configs/config_jepa_finetune.yaml
python experiments/run_finetune.py --config configs/config_dino_finetune.yaml
python experiments/run_finetune.py --config configs/config_resnet50_finetune.yaml
python experiments/run_finetune.py --config configs/config_vit_finetune.yaml
```

Useful flags: `--device <gpu id>`, `--seed <int>` (overrides `meta.seed`) and, for fine-tuning, `--checkpoint <path>` (overrides `finetune.checkpoint`).

Fine-tuning I-JEPA and DINO loads the pretrained encoder from `logs/pretrain_jepa/jepa-latest.pt` and `logs/pretrain_dino/dino-latest.pt`, so pretraining must finish first.

To plot confusion matrices from any run:

```bash
python evaluation/plot_confusion_matrix.py \
    --csv logs/pretrain_jepa/linear_probe_artifacts/jepa-best-confusion-matrix.csv --title I-JEPA \
    --csv logs/pretrain_dino/linear_probe_artifacts/dino-best-confusion-matrix.csv --title DINO \
    --out docs/figures/linear_probe_confusion_matrices.png
```

See [docs/reproducibility.md](docs/reproducibility.md) for how seeding, determinism and dataset pinning work, and for known differences between the report text and the committed configurations.

## Repository layout

```
configs/       YAML configs, one per experiment
dataset/       Hugging Face data loading, the seeded train/val split and the SSL dataloaders
models/        I-JEPA, DINO, ResNet50 and torchvision ViT backbones
training/      Pretraining loops, linear probe, fine-tuning, transforms, seeding
experiments/   Command-line entry points
evaluation/    Confusion-matrix plotting
scripts/       reproduce.sh, which runs the whole pipeline
docs/          Detailed project documentation
```

## Documentation

- [docs/overview.md](docs/overview.md): motivation, research question and experimental design
- [docs/data.md](docs/data.md): datasets, split and preprocessing
- [docs/methods.md](docs/methods.md): model architectures and training procedures with all hyperparameters
- [docs/code_structure.md](docs/code_structure.md): how the code is organized and what each run outputs
- [docs/reproducibility.md](docs/reproducibility.md): environment, seeds, determinism and known caveats
- [docs/results.md](docs/results.md): full results and discussion

## License

See [LICENSE](LICENSE). The I-JEPA and DINO model code under `models/` is adapted from Meta's official implementations and keeps its original copyright headers.
