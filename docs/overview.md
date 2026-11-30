# Project overview

## Motivation

Colorectal cancer (CRC) is diagnosed mainly by examining hematoxylin and eosin (H&E) stained tissue sections under the microscope. In 2022 it caused more than 1.9 million new cases and more than 900,000 deaths worldwide. Manual assessment is slow, needs expert pathologists, and depends on the observer, the staining protocol and the scanner. Automated patch-level tissue classification can make this work more scalable and consistent.

Supervised deep learning works well for this task, but it needs large labeled datasets. Expert annotation is expensive, while unlabeled tissue images are easy to collect. **Self-supervised learning (SSL)** first learns visual representations from unlabeled images and then adapts them with few or no labels, which makes it a natural fit for pathology.

## Research question

> Can self-supervised Vision Transformer representations match or beat fully supervised baselines for colorectal tissue classification when every model is trained and evaluated under the same protocol?

Published results on NCT-CRC-HE-100K are hard to compare because studies use different splits, preprocessing, augmentations, pretrained weights, schedules and metrics. The dataset also has known biases (color-normalization artifacts, JPEG artifacts, corrupted samples), so high internal accuracy does not always mean good morphology-based learning. This project controls those factors.

## Compared methods

| Method | Learning strategy | Backbone | Role |
|--------|-------------------|----------|------|
| **I-JEPA** | Self-supervised: predicts the latent representations of masked target blocks from a visible context block | ViT-Small/16 | SSL candidate |
| **DINO** | Self-supervised: teacher–student self-distillation with multi-crop augmentation | ViT-Small/16 | SSL candidate |
| **ResNet50** | Fully supervised | ResNet50 | Convolutional baseline |
| **Supervised ViT** | Fully supervised | ViT-B/16 | Transformer baseline |

Having both a CNN and a ViT among the supervised baselines separates the effect of the **architecture** (CNN vs. transformer) from the effect of the **learning strategy** (self-supervised vs. supervised).

## Experimental design

1. **Self-supervised pretraining.** I-JEPA and DINO are pretrained on the NCT-CRC-HE-100K training split without labels.
2. **Linear probe.** The pretrained encoder is frozen. Features are extracted once, and a single linear layer is trained on the labeled NCT training split and evaluated on CRC-VAL-HE-7K. This measures how linearly separable the learned representations are.
3. **Fine-tuning.** A new 9-class linear head is attached to each pretrained encoder, and the whole network is trained end to end on the labeled NCT training split.
4. **Supervised baselines.** ResNet50 and ViT-B/16 are trained on the same labeled split.
5. **Evaluation.** Every model is evaluated on the NCT validation split (internal) and on CRC-VAL-HE-7K (external) with accuracy, macro precision, macro recall, macro F1 and balanced accuracy.

The external test set is what matters most: it comes from 50 different patients and shows how well each model generalizes beyond the training distribution.

## Summary of findings

- With frozen encoders, DINO's features are more linearly separable than I-JEPA's.
- After fine-tuning, both SSL models improve substantially, and DINO stays ahead of I-JEPA.
- The supervised ViT has the best external accuracy, while DINO has the best class-balanced metrics (macro precision, macro recall, macro F1 and balanced accuracy). The ranking depends on the metric.
- All models score close to 1.0 on the internal validation split but only about 0.81–0.83 on the external test set, so internal validation clearly overestimates generalization.
- Different models are best for different tissue classes.

See [results.md](results.md) for the numbers and discussion.
