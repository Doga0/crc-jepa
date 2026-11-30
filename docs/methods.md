# Methods

All hyperparameters below are the values in `configs/`. Where the report text describes something different, the difference is listed in [reproducibility.md](reproducibility.md#differences-between-the-report-and-the-configs).

## Backbones

| Model | Implementation | Embedding | Feature used for classification |
|-------|----------------|-----------|---------------------------------|
| I-JEPA encoder | `models/jepa/vision_transformer.py::vit_small` (patch 16, depth 12, 6 heads, sin-cos positional embeddings, no CLS token) | 384 | Mean of the final patch tokens after LayerNorm |
| DINO backbone | `models/dino/vision_transformer.py::vit_small` (patch 16, depth 12, 6 heads, learned positional embeddings, CLS token) | 384 | CLS token after LayerNorm |
| ResNet50 | `torchvision.models.resnet50`, randomly initialized (`finetune.pretrained: false`) | 2048 | Global-average-pooled output (the `fc` layer is removed) |
| Supervised ViT | `torchvision.models.vit_b_16`, randomly initialized (`vit.pretrained: false`) | 768 | CLS token (the `heads` layer is removed) |

Every classifier is a single `nn.Linear(embedding, 9)` head on top of the backbone feature.

## I-JEPA pretraining

Config: `configs/config_jepa_pretrain.yaml` · Code: `training/pretrain_jepa.py`

I-JEPA predicts the representations of several target blocks from one context block, entirely in latent space:

1. `models/jepa/collator.py::MaskCollator` samples masks on the 14 × 14 patch grid: **1 context (encoder) block** with scale 0.85–1.0 and **4 target (predictor) blocks** with scale 0.15–0.20 and aspect ratio 0.75–1.5. Targets are removed from the context (`allow_overlap: false`), and at least 10 patches are kept (`min_keep`).
2. The **target encoder** (an EMA copy of the encoder) embeds the full image. Its output is layer-normalized, and the target-block tokens are gathered.
3. The **context encoder** embeds only the context patches. The **predictor** (a narrow ViT with depth 12 and width 384) predicts the target-block tokens from them.
4. The loss is the smooth-L1 distance between predicted and target representations.
5. The target encoder is updated by EMA with momentum rising linearly from 0.996 to 1.0.

| Setting | Value |
|---------|-------|
| Epochs | 300 |
| Batch size | 512 (175 iterations per epoch) |
| Optimizer | AdamW (bias and normalization parameters have no weight decay) |
| Learning rate | linear warmup 2e-4 → 1e-3 over 40 epochs, then cosine to 1e-6 |
| Weight decay | cosine 0.04 → 0.4 |
| Precision | bfloat16 autocast |
| Checkpoints | `jepa-latest.pt` every epoch, `jepa-ep{N}.pt` every 50 epochs, `jepa-best-probe.pt` |

## DINO pretraining

Config: `configs/config_dino_pretrain.yaml` · Code: `training/pretrain_dino.py`, `models/dino/model.py`

DINO trains a student network to match the output distribution of a momentum teacher on different views of the same image:

1. Each image gives **2 global crops** (224 px) and **8 local crops** (96 px). The teacher sees only the global crops, and the student sees all 10.
2. Both networks use a ViT-Small backbone followed by a **projection head**: a 3-layer MLP with hidden size 2048, bottleneck 256, a weight-normalized last layer and 65,536 output dimensions.
3. The loss is the cross-entropy between the centered, sharpened teacher output (temperature 0.04, center momentum 0.9) and the student output (temperature 0.1), averaged over all (teacher view, student view) pairs where the two views differ.
4. The teacher is updated by EMA with momentum following a cosine schedule from 0.996 to 1.0.

| Setting | Value |
|---------|-------|
| Epochs | 300 |
| Batch size | 512 |
| Optimizer | AdamW (bias and normalization parameters have no weight decay) |
| Learning rate | linear warmup 0 → 5e-4 over 40 epochs, then cosine to 1e-6 |
| Weight decay | cosine 0.04 → 0.4 |
| Gradient clipping | per-parameter norm 3.0 |
| Last layer frozen | during the first epoch |
| Drop path | 0.0 |
| Precision | bfloat16 autocast |

The teacher backbone is saved as `encoder` in the checkpoint and is the network used for linear probing and fine-tuning.

## Linear probe

Code: `training/linear_probe.py` (called from both pretraining loops)

The probe runs **every 10 pretraining epochs and after the last epoch**:

1. The encoder is frozen and put in eval mode.
2. Features are extracted **once** for the 90,000 NCT training images and the 7,180 CRC-VAL-HE-7K images using the deterministic eval transform.
3. A linear layer (truncated-normal init, std 0.01) is trained on the cached NCT features for **5 epochs** with AdamW (learning rate 1e-3, no weight decay) and batch size 512.
4. The probe is evaluated on the CRC-VAL-HE-7K features.

Results are saved to `logs/pretrain_<method>/linear_probe_artifacts/` for every probe (`<tag>-epoch-XXXX*`), the best probe so far by macro F1 (`<tag>-best*`) and the final epoch (`<tag>-final*`).

## Fine-tuning and supervised baselines

Config: `configs/config_{jepa,dino,resnet50,vit}_finetune.yaml` · Code: `training/finetune.py`

All four models use the same loop: cross-entropy loss, AdamW with **separate learning rates for the backbone and the head**, and a cosine learning-rate schedule over the maximum number of epochs. Every epoch, the model is evaluated on the NCT validation split and on CRC-VAL-HE-7K.

| Setting | I-JEPA | DINO | ResNet50 | Supervised ViT |
|---------|--------|------|----------|----------------|
| Initialization | I-JEPA encoder (`logs/pretrain_jepa/jepa-latest.pt`) | DINO teacher backbone (`logs/pretrain_dino/dino-latest.pt`) | random | random |
| Max epochs | 50 | 50 | 300 | 300 |
| Early-stopping patience (val macro F1) | 10 | 10 | 25 | 25 |
| Batch size | 512 | 512 | 512 | 512 |
| Backbone / head learning rate | 1e-5 / 1e-3 | 1e-5 / 1e-3 | 1e-5 / 1e-3 | 3e-4 / 3e-4 |
| Minimum learning rate (cosine) | 1e-6 | 1e-6 | 1e-6 | 1e-6 |
| Weight decay | 1e-4 | 1e-4 | 1e-4 | 0.05 |
| Backbone frozen for the first | 2 epochs | 2 epochs | 2 epochs | 0 epochs |
| Train crop scale | 0.6–1.0 | 0.6–1.0 | 0.6–1.0 | 0.3–1.0 |
| Precision | bfloat16 | bfloat16 | bfloat16 | bfloat16 |

**Early stopping** (`finetune.early_stopping`) tracks `val_macro_f1`. Training stops when the metric has not improved for `patience` consecutive epochs.

**Model selection.** The reported numbers come from the epoch with the **best validation macro F1**. That checkpoint is saved as `<tag>-finetune-best-val.pt`, and its metrics are exported as `finetune_artifacts/<tag>-best-val*`. The code also saves a `best-test` checkpoint for monitoring, but it is not used for model selection because that would leak test information.

## Metrics

Code: `training/finetune.py::compute_metrics`, `training/linear_probe.py::compute_classification_metrics`

Metrics are computed from the confusion matrix (rows are true labels, columns are predictions) without scikit-learn:

- **Accuracy:** correct predictions / all predictions.
- **Macro precision / recall / F1:** unweighted mean of the per-class values. Classes with no samples are ignored.
- **Balanced accuracy:** the mean per-class recall, so it is equal to macro recall.
- **Per-class accuracy:** one-vs-rest accuracy, (TP + TN) / N.
