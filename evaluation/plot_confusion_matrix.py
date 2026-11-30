"""Plot confusion matrices saved by the training code.

Both pretraining (linear probe) and fine-tuning write confusion matrices as CSV
files with the layout ``true/pred, <class_1>, ..., <class_n>`` (rows = true
labels, columns = predicted labels), e.g.

    logs/pretrain_jepa/linear_probe_artifacts/jepa-best-confusion-matrix.csv
    logs/finetune_dino/finetune_artifacts/dino-best-val-test-confusion-matrix.csv

Example (reproduces the linear-probe figure in docs/figures):

    python evaluation/plot_confusion_matrix.py \
        --csv logs/pretrain_jepa/linear_probe_artifacts/jepa-best-confusion-matrix.csv \
        --title "I-JEPA" \
        --csv logs/pretrain_dino/linear_probe_artifacts/dino-best-confusion-matrix.csv \
        --title "DINO" \
        --out docs/figures/linear_probe_confusion_matrices.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def read_confusion_matrix_csv(path: str | Path) -> Tuple[np.ndarray, List[str]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    labels = rows[0][1:]
    cm = np.array([[int(float(v)) for v in row[1:]] for row in rows[1:]], dtype=np.int64)

    if cm.shape != (len(labels), len(labels)):
        raise ValueError(f"Malformed confusion matrix in {path}: shape={cm.shape}, labels={labels}")

    return cm, labels


def plot_confusion_matrix(ax, cm, labels, title, normalize=False):
    if normalize:
        cm_display = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_display = np.nan_to_num(cm_display)
    else:
        cm_display = cm

    im = ax.imshow(cm_display, cmap="Blues")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    threshold = cm_display.max() / 2

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text = f"{cm_display[i, j]:.2f}" if normalize else str(cm[i, j])

            ax.text(
                j, i, text,
                ha="center",
                va="center",
                color="white" if cm_display[i, j] > threshold else "black",
                fontsize=8,
            )

    return im


def parse_args():
    parser = argparse.ArgumentParser(description="Plot one or more confusion-matrix CSV files side by side")
    parser.add_argument("--csv", action="append", required=True, help="Confusion-matrix CSV (repeatable)")
    parser.add_argument("--title", action="append", default=None, help="Panel title (repeatable, same order as --csv)")
    parser.add_argument("--normalize", action="store_true", help="Row-normalize (per-class recall)")
    parser.add_argument("--out", required=True, help="Output image path (.png, .pdf, ...)")
    return parser.parse_args()


def main():
    args = parse_args()

    titles = args.title or [Path(p).stem for p in args.csv]

    if len(titles) != len(args.csv):
        raise ValueError("Pass exactly one --title per --csv (or none at all).")

    fig, axes = plt.subplots(1, len(args.csv), figsize=(9 * len(args.csv), 8), squeeze=False)

    for ax, path, title in zip(axes[0], args.csv, titles):
        cm, labels = read_confusion_matrix_csv(path)
        im = plot_confusion_matrix(ax, cm, labels, f"{title} Confusion Matrix", normalize=args.normalize)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
