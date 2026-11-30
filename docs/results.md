# Results

All numbers come from the project report. "Test" always means the external **CRC-VAL-HE-7K** set (7,180 images). "Val" is the 10,000-image held-out NCT-CRC-HE-100K split.

## 1. Linear probe

A linear classifier trained for 5 epochs on frozen features of the 90,000 NCT training images and evaluated on CRC-VAL-HE-7K.

### Overall

| Model  | Accuracy  | Macro F1  | Macro precision | Macro recall |
|--------|-----------|-----------|-----------------|--------------|
| I-JEPA | 0.772     | 0.727     | 0.739           | 0.732        |
| DINO   | **0.799** | **0.768** | **0.797**       | **0.784**    |

### Per class

| Model | Metric | ADI | BACK | DEB | LYM | MUC | MUS | NORM | STR | TUM |
|-------|--------|-----|------|-----|-----|-----|-----|------|-----|-----|
| I-JEPA | Precision | 0.985 | 0.913 | 0.466 | 0.856 | 0.969 | 0.357 | 0.682 | 0.625 | 0.791 |
|        | Recall    | 0.723 | 1.000 | 0.560 | 0.943 | 0.876 | 0.535 | 0.781 | 0.380 | 0.792 |
|        | F1        | **0.834** | 0.954 | 0.509 | **0.897** | **0.920** | 0.429 | **0.728** | 0.473 | 0.791 |
|        | Accuracy  | 0.946 | 0.989 | 0.949 | 0.981 | 0.978 | 0.882 | 0.940 | 0.950 | 0.928 |
| DINO   | Precision | 0.882 | 0.966 | 0.497 | 0.855 | 0.983 | 0.696 | 0.611 | 0.866 | 0.787 |
|        | Recall    | 0.667 | 1.000 | 0.959 | 0.834 | 0.831 | 0.671 | 0.718 | 0.413 | 0.959 |
|        | F1        | 0.759 | **0.983** | **0.655** | 0.844 | 0.901 | **0.683** | 0.660 | **0.559** | **0.865** |
|        | Accuracy  | 0.921 | 0.996 | 0.952 | 0.973 | 0.974 | 0.949 | 0.924 | 0.962 | 0.948 |

Per-class accuracy is one-vs-rest accuracy.

![Linear-probe confusion matrices](figures/linear_probe_confusion_matrices.png)

**Observations**

- DINO's frozen features are more linearly separable overall (+2.7 points accuracy, +4.1 points macro F1).
- Both models separate BACK and LYM almost perfectly.
- I-JEPA is strong on BACK, LYM and MUC but weak on MUS (F1 0.429) and STR (F1 0.473). Many ADI patches are predicted as MUS.
- DINO is better on DEB, MUS, STR and especially TUM (F1 0.865 vs. 0.791). Its main error is ADI patches predicted as MUS or NORM.
- Most confusion happens between the morphologically similar or heterogeneous classes MUS, STR, NORM and TUM.

## 2. Fine-tuning and supervised baselines

| Model | Split | Accuracy | Macro precision | Macro recall | Macro F1 | Balanced accuracy |
|-------|-------|----------|-----------------|--------------|----------|-------------------|
| I-JEPA | Train | 0.9819 | 0.9818 | 0.9819 | 0.9819 | 0.9819 |
|        | Val   | 0.9802 | 0.9802 | 0.9797 | 0.9799 | 0.9797 |
|        | Test  | 0.8120 | 0.7920 | 0.7997 | 0.7810 | 0.7997 |
| DINO   | Train | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
|        | Val   | **0.9997** | **0.9998** | **0.9997** | **0.9997** | **0.9997** |
|        | Test  | 0.8213 | **0.8121** | **0.8189** | **0.8004** | **0.8189** |
| ResNet50 | Train | 0.9977 | 0.9977 | 0.9977 | 0.9977 | 0.9977 |
|          | Val   | 0.9908 | 0.9906 | 0.9907 | 0.9907 | 0.9907 |
|          | Test  | 0.8249 | 0.7972 | 0.8039 | 0.7931 | 0.8039 |
| Vision Transformer | Train | 0.9984 | 0.9983 | 0.9983 | 0.9983 | 0.9983 |
|                    | Val   | 0.9984 | 0.9986 | 0.9982 | 0.9984 | 0.9982 |
|                    | Test  | **0.8263** | 0.8047 | 0.8155 | 0.7983 | 0.8155 |

### External test ranking

| Rank | Accuracy | Macro F1 | Balanced accuracy |
|------|----------|----------|-------------------|
| 1 | ViT 0.8263 | DINO 0.8004 | DINO 0.8189 |
| 2 | ResNet50 0.8249 | ViT 0.7983 | ViT 0.8155 |
| 3 | DINO 0.8213 | ResNet50 0.7931 | ResNet50 0.8039 |
| 4 | I-JEPA 0.8120 | I-JEPA 0.7810 | I-JEPA 0.7997 |

### Best model per class (external test, fine-tuned models)

| Class | Best model | Precision | Recall | F1 | Accuracy |
|-------|-----------|-----------|--------|----|----------|
| ADI  | ResNet50 | 0.9699 | 0.7945 | 0.8735 | 0.9571 |
| BACK | I-JEPA   | 0.9680 | 1.0000 | 0.9837 | 0.9961 |
| DEB  | DINO     | 0.7205 | 0.9735 | 0.8281 | 0.9809 |
| LYM  | DINO     | 0.9336 | 0.9984 | 0.9649 | 0.9936 |
| MUC  | DINO     | 0.9843 | 0.9082 | 0.9447 | 0.9847 |
| MUS  | ResNet50 | 0.5973 | 0.7416 | 0.6616 | 0.9375 |
| NORM | I-JEPA   | 0.8426 | 0.6721 | 0.7477 | 0.9532 |
| STR  | DINO     | 0.7765 | 0.4703 | 0.5858 | 0.9610 |
| TUM  | ResNet50 | 0.8338 | 0.9562 | 0.8908 | –      |

The report gives no one-vs-rest accuracy for TUM.

## 3. Discussion

**Linear probe vs. fine-tuning.** Fine-tuning improves both SSL encoders a lot on the external set. Macro F1 rises from 0.727 to 0.781 for I-JEPA and from 0.768 to 0.800 for DINO. The SSL representations are good starting points, and supervised adaptation adds a clear gain on top.

**DINO vs. I-JEPA.** DINO beats I-JEPA in both settings and on every class-balanced metric. A plausible explanation is that DINO's self-distillation and multi-crop objective encourages more discriminative, semantically clustered features. I-JEPA's latent-prediction objective seems to capture contextual structure that helps on some classes (BACK, NORM) but not across the board.

**SSL vs. supervised baselines.** The supervised ViT has the best external accuracy (0.8263), with ResNet50 close behind (0.8249). DINO has the best macro F1 and balanced accuracy, which means it does not rely on the large or easy classes. With 90,000 labeled patches, fully supervised training stays highly competitive. Self-supervised pretraining helps, but it is not automatically better in this data regime.

**Validation vs. external test.** Every model scores 0.98–1.00 on the NCT validation split and only 0.81–0.83 accuracy on CRC-VAL-HE-7K. The validation split is patch-level and comes from the same source as training. The external set differs in patients and possibly in staining, acquisition and dataset-specific artifacts. Internal validation clearly overestimates real generalization, so external testing is essential.

**No universal winner.** Different models are best on different classes: ResNet50 on ADI, MUS and TUM, I-JEPA on BACK and NORM, and DINO on DEB, LYM, MUC and STR. Convolutional features may suit texture-dominated tissue, while SSL ViT features may capture more contextual patterns. This suggests ensembles could help.

## 4. Conclusion and future work

- DINO gives the best **class-balanced** external performance, and the supervised ViT gives the best **overall accuracy**. The model ranking depends on the metric.
- Self-supervised ViT pretraining is a promising strategy for colorectal histopathology, especially when balanced per-class performance matters. Supervised baselines stay strong when many labels are available.
- Future work: more external cohorts (other institutions, scanners and staining protocols), larger ViT backbones, more SSL methods, and patient-level or whole-slide-level evaluation.

## References

1. World Health Organization. *Colorectal cancer*, fact sheet, 2026.
2. Kather, J. N., Halama, N., & Marx, A. *100,000 histological images of human colorectal cancer and healthy tissue*. Zenodo, 2018. doi:10.5281/zenodo.1214456
3. Assran, M. et al. *Self-supervised learning from images with a joint-embedding predictive architecture*. CVPR 2023.
4. Caron, M. et al. *Emerging properties in self-supervised vision transformers*. ICCV 2021.
5. He, K. et al. *Deep residual learning for image recognition*. CVPR 2016.
6. Dosovitskiy, A. et al. *An image is worth 16x16 words: Transformers for image recognition at scale*. ICLR 2021.
7. Macenko, M. et al. *A method for normalizing histology slides for quantitative analysis*. ISBI 2009.
8. Ignatov, A., & Malivenko, G. *NCT-CRC-HE: Not all histopathological datasets are equally useful*. ECCV 2024.
9. Loshchilov, I., & Hutter, F. *Decoupled weight decay regularization*. arXiv:1711.05101, 2017.
