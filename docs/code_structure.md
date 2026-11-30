# Code structure

```
crc-jepa/
├── configs/
│   ├── config_jepa_pretrain.yaml       I-JEPA SSL pretraining + periodic linear probe
│   ├── config_dino_pretrain.yaml       DINO SSL pretraining + periodic linear probe
│   ├── config_jepa_finetune.yaml       Fine-tune the I-JEPA encoder
│   ├── config_dino_finetune.yaml       Fine-tune the DINO backbone
│   ├── config_resnet50_finetune.yaml   Supervised ResNet50 baseline
│   └── config_vit_finetune.yaml        Supervised ViT-B/16 baseline
├── dataset/
│   └── crc_loader.py                   HF loading, seeded NCT split, SSL + probe dataloaders
├── models/
│   ├── jepa/                           I-JEPA ViT encoder/predictor, mask collator, LR/WD schedulers
│   ├── dino/                           DINO ViT, projection head, multi-crop wrapper, DINO loss
│   ├── resnet50/model.py               torchvision ResNet50 feature extractor
│   └── vit/model.py                    torchvision ViT feature extractor
├── training/
│   ├── pretrain_jepa.py                I-JEPA training loop
│   ├── pretrain_dino.py                DINO training loop
│   ├── linear_probe.py                 Frozen-feature linear probe + metrics
│   ├── finetune.py                     Shared fine-tuning loop for all four models
│   ├── transforms.py                   SSL, multi-crop and eval transforms
│   ├── reproducibility.py              set_seed()
│   └── logging.py                      Timers, CSV logger, meters
├── experiments/
│   ├── run_pretrain.py                 CLI: python experiments/run_pretrain.py --config ...
│   └── run_finetune.py                 CLI: python experiments/run_finetune.py --config ...
├── evaluation/
│   └── plot_confusion_matrix.py        Plot confusion-matrix CSVs
├── scripts/
│   └── reproduce.sh                    Run the full pipeline in order
└── docs/                               This documentation
```

## Execution flow

```
experiments/run_pretrain.py
  ├─ load YAML config, apply CLI overrides (--method, --seed)
  ├─ training.reproducibility.set_seed(meta.seed, meta.deterministic)
  └─ training.pretrain_{jepa,dino}.pretrain(cfg)
       ├─ dataset.crc_loader.make_crc_ssl_and_probe_loaders(cfg)
       │     -> SSL train/val loaders (NCT split) + probe train (NCT) / test (CRC-VAL-HE-7K) loaders
       ├─ for each epoch: SSL step -> SSL val loss -> (every 10 epochs) linear probe -> checkpoint
       └─ outputs in logging.folder

experiments/run_finetune.py
  ├─ load YAML config, apply CLI overrides (--method, --checkpoint, --seed)
  ├─ set_seed(...)
  └─ training.finetune.finetune(cfg)
       ├─ build_finetune_loaders(cfg)  -> NCT train / NCT val / CRC-VAL-HE-7K test
       ├─ load_{jepa,dino,resnet50,vit}_finetune_model(cfg)
       ├─ for each epoch: train -> val -> test -> CSV row -> artifacts -> checkpoints -> early stopping
       └─ outputs in logging.folder
```

## Configuration reference

Common keys used by every config:

| Key | Meaning |
|-----|---------|
| `meta.method` | `jepa`, `dino`, `resnet50` or `vit` |
| `meta.seed` | Global seed passed to `set_seed` (0 for pretraining, 42 for fine-tuning) |
| `meta.deterministic` | `true` forces deterministic cuDNN/cuBLAS kernels (slower) |
| `meta.use_bfloat16` | bfloat16 autocast on CUDA (turned off automatically on CPU) |
| `data.nct_hf_dataset` / `nct_hf_split` / `nct_hf_revision` | Hugging Face source of NCT-CRC-HE-100K |
| `data.crc_val_hf_dataset` / `crc_val_hf_split` / `crc_val_hf_revision` | Hugging Face source of CRC-VAL-HE-7K |
| `data.nct_ssl_val_size`, `nct_ssl_split_seed`, `nct_ssl_split_json` | Train/val split definition (see [data.md](data.md)) |
| `data.cache_dir` | Optional Hugging Face cache directory |
| `data.num_workers`, `pin_mem`, `batch_size` | DataLoader settings |
| `augmentation.*` | Normalization, crops, flips and optional color/blur/stain augmentations |
| `logging.folder` | Output directory, relative to the repository root |
| `logging.write_tag` | Filename prefix for checkpoints and CSVs |

Pretraining-only keys: `mask.*` (I-JEPA masking), `optimization.*` (epochs, LR/WD schedule, EMA), `dino.*` (head and loss), `linear_probe.*` (probe schedule and optimizer), `meta.load_checkpoint` / `meta.read_checkpoint` (resume I-JEPA from a checkpoint).

Fine-tuning-only keys: `finetune.*` (checkpoint, epochs, early stopping, learning rates, freezing, scheduler, optional `max_train_samples` subset), `vit.*` (torchvision ViT variant and weights).

## Outputs

### Pretraining (`logs/pretrain_<method>/`)

| File | Content |
|------|---------|
| `params-ijepa.yaml` / `params-dino.yaml` | The resolved config used for the run |
| `<tag>.csv` | I-JEPA only: per-iteration loss, mask sizes and step time |
| `<tag>-epoch-metrics.csv` | Per epoch: train SSL loss, NCT validation SSL loss and linear-probe metrics when a probe ran |
| `<tag>-latest.pt` | Latest checkpoint (encoder, predictor/teacher, optimizer, ...) |
| `<tag>-ep{N}.pt` | Snapshot every 50 epochs |
| `<tag>-best-probe.pt` | Checkpoint with the best linear-probe macro F1 |
| `linear_probe_artifacts/<tag>-{epoch-XXXX,best,final}.json` | Probe summary, confusion matrix and per-class metrics |
| `linear_probe_artifacts/<tag>-*-confusion-matrix.csv` | Confusion matrix (rows true, columns predicted) |
| `linear_probe_artifacts/<tag>-*-per-class-metrics.csv` | Support, TP/FP/FN/TN, precision, recall, F1 and accuracy per class |

### Fine-tuning (`logs/finetune_<method>/`)

| File | Content |
|------|---------|
| `<tag>-finetune.csv` | Per epoch: loss and all metrics for train/val/test, learning rates and early-stopping state |
| `<tag>-finetune-latest.pt` | Latest model, metrics and config |
| `<tag>-finetune-best-val.pt` | Model at the best validation macro F1 (**used for reporting**) |
| `<tag>-finetune-best-test.pt` | Model at the best test macro F1 (monitoring only) |
| `finetune_artifacts/<tag>-{epoch-XXXX,best-val,best-test,final}.json` | Detailed metrics per split |
| `finetune_artifacts/<tag>-<prefix>-<split>-confusion-matrix.csv` | Confusion matrices |
| `finetune_artifacts/<tag>-<prefix>-<split>-per-class-metrics.csv` | Per-class metrics |

## Third-party code

- `models/jepa/` is adapted from Meta's [I-JEPA](https://github.com/facebookresearch/ijepa) repository (encoder, predictor, mask collator, schedulers).
- `models/dino/` is adapted from Meta's [DINO](https://github.com/facebookresearch/dino) repository (ViT, projection head, loss).
- ResNet50 and ViT-B/16 come from `torchvision.models`.
