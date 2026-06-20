from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW

from models.jepa.utils import trunc_normal_


class LinearProbe(nn.Module):
    """
    Single linear classification head on top of frozen encoder features.

    Input:
        features: [B, D]

    Output:
        logits: [B, num_classes]
    """

    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()

        self.linear = nn.Linear(in_dim, num_classes)

        trunc_normal_(self.linear.weight, std=0.01)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def unpack_labeled_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Supports both dataloader formats:

    1. Dict format:
        {
            "image": image_tensor,
            "label": label_tensor
        }

    2. Tuple format:
        images, labels
    """

    if isinstance(batch, dict):
        return batch["image"], batch["label"]

    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return batch[0], batch[1]

    raise TypeError(
        "Unsupported labeled batch format. "
        "Expected dict with keys ['image', 'label'] or tuple(images, labels)."
    )


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def compute_confusion_matrix(
    preds: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """
    Computes confusion matrix without sklearn.

    Convention:
        rows    = true labels
        columns = predicted labels
    """

    preds = preds.detach().cpu().long().view(-1)
    labels = labels.detach().cpu().long().view(-1)

    valid = (
        (labels >= 0)
        & (labels < num_classes)
        & (preds >= 0)
        & (preds < num_classes)
    )

    labels = labels[valid]
    preds = preds[valid]

    indices = labels * num_classes + preds
    cm = torch.bincount(
        indices,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)

    return cm.long()


def compute_classification_metrics(
    preds: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Computes overall, macro, per-class metrics and confusion matrix.

    Per-class accuracy is one-vs-rest accuracy:
        (TP + TN) / (TP + TN + FP + FN)

    Per-class recall is equivalent to class-wise sample accuracy:
        TP / support
    """

    cm = compute_confusion_matrix(
        preds=preds,
        labels=labels,
        num_classes=num_classes,
    )

    total = int(cm.sum().item())
    correct = int(torch.diag(cm).sum().item())

    per_class: Dict[str, Dict[str, float | int | str]] = {}

    f1s = []
    precisions = []
    recalls = []

    for c in range(num_classes):
        class_name = (
            str(class_names[c])
            if class_names is not None and c < len(class_names)
            else str(c)
        )

        tp = int(cm[c, c].item())
        support = int(cm[c, :].sum().item())
        predicted = int(cm[:, c].sum().item())

        fn = support - tp
        fp = predicted - tp
        tn = total - tp - fp - fn

        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2.0 * precision * recall, precision + recall)
        accuracy = _safe_div(tp + tn, total)

        per_class[class_name] = {
            "class_index": c,
            "class_name": class_name,
            "support": support,
            "predicted": predicted,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy,
        }

        # Keep the old behavior: macro metrics ignore absent classes.
        if support > 0:
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

    macro_precision = float(np.mean(precisions)) if len(precisions) > 0 else 0.0
    macro_recall = float(np.mean(recalls)) if len(recalls) > 0 else 0.0
    macro_f1 = float(np.mean(f1s)) if len(f1s) > 0 else 0.0
    balanced_acc = macro_recall
    overall_acc = _safe_div(correct, total)

    return {
        "accuracy": overall_acc,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def compute_macro_f1_and_balanced_accuracy(
    preds: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> Tuple[float, float]:
    """
    Backward-compatible helper.

    Computes:
        - macro F1
        - balanced accuracy

    Does not require sklearn.
    """

    metrics = compute_classification_metrics(
        preds=preds,
        labels=labels,
        num_classes=num_classes,
    )

    return metrics["macro_f1"], metrics["balanced_accuracy"]


@torch.no_grad()
def extract_features(
    encoder: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extracts frozen encoder features once.

    This is better than recomputing encoder features at every linear-probe
    epoch, especially when probing every 10-20 pretraining epochs.

    Returns:
        features: [N, D] on CPU
        labels:   [N] on CPU
    """

    encoder.eval()

    all_features = []
    all_labels = []

    for batch in loader:
        images, labels = unpack_labeled_batch(batch)

        images = images.to(device, non_blocking=True)

        features = encoder.forward_features(images)

        all_features.append(features.detach().cpu())
        all_labels.append(labels.detach().cpu())

    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0).long()

    return features, labels


def train_linear_head_from_features(
    probe: LinearProbe,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    cfg: Dict[str, Any],
    device: torch.device,
    logger=None,
) -> None:
    """
    Trains only the linear head using cached features.
    Encoder is not used here.
    """

    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 0.0))
    epochs = int(cfg.get("epochs", 5))
    batch_size = int(cfg.get("feature_batch_size", cfg.get("batch_size", 256)))

    train_ds = TensorDataset(train_features, train_labels)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    probe.to(device)
    probe.train()

    optimizer = AdamW(
        probe.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        probe.train()

        total_loss = 0.0
        total = 0

        for features, labels in train_loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = probe(features)
            loss = criterion(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bs = labels.size(0)
            total_loss += loss.item() * bs
            total += bs

        avg_loss = total_loss / max(total, 1)

        if logger is not None:
            logger.info(
                f"Linear probe epoch {epoch + 1}/{epochs} | "
                f"train_loss={avg_loss:.4f}"
            )


@torch.no_grad()
def evaluate_linear_head_from_features(
    probe: LinearProbe,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    num_classes: int,
    device: torch.device,
    batch_size: int = 512,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluates linear probe on cached test features.
    """

    test_ds = TensorDataset(test_features, test_labels)

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    criterion = nn.CrossEntropyLoss()

    probe.eval()

    total_loss = 0.0
    total = 0
    correct = 0

    all_preds = []
    all_labels = []

    for features, labels in test_loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = probe(features)
        loss = criterion(logits, labels)

        preds = logits.argmax(dim=1)

        bs = labels.size(0)

        total_loss += loss.item() * bs
        total += bs
        correct += (preds == labels).sum().item()

        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    all_preds = torch.cat(all_preds, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    metrics = compute_classification_metrics(
        preds=all_preds,
        labels=all_labels,
        num_classes=num_classes,
        class_names=class_names,
    )

    return {
        "probe_loss": total_loss / max(total, 1),
        "probe_acc": correct / max(total, 1),
        "probe_macro_f1": metrics["macro_f1"],
        "probe_balanced_acc": metrics["balanced_accuracy"],
        "probe_macro_precision": metrics["macro_precision"],
        "probe_macro_recall": metrics["macro_recall"],
        "probe_confusion_matrix": metrics["confusion_matrix"],
        "probe_per_class_metrics": metrics["per_class"],
    }


def train_and_eval_linear_probe(
    encoder: nn.Module,
    probe_train_loader: DataLoader,
    probe_test_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    args: Dict[str, Any],
    logger=None,
    class_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Main function called from pretrain.py.

    Flow:
        1. Freeze encoder.
        2. Extract train features from NCT labeled train.
        3. Extract test features from CRC-VAL-HE-7K.
        4. Train linear head.
        5. Evaluate macro F1 / balanced accuracy / acc / loss.
        6. Return class-wise metrics and confusion matrix.

    This matches your pretraining monitoring protocol.
    """

    probe_cfg = args.get("linear_probe", {})

    for p in encoder.parameters():
        p.requires_grad_(False)

    encoder.eval()

    if logger is not None:
        logger.info("Extracting linear-probe train features...")

    train_features, train_labels = extract_features(
        encoder=encoder,
        loader=probe_train_loader,
        device=device,
    )

    if logger is not None:
        logger.info(
            f"Train features extracted: "
            f"features={tuple(train_features.shape)} labels={tuple(train_labels.shape)}"
        )
        logger.info("Extracting linear-probe test features...")

    test_features, test_labels = extract_features(
        encoder=encoder,
        loader=probe_test_loader,
        device=device,
    )

    if logger is not None:
        logger.info(
            f"Test features extracted: "
            f"features={tuple(test_features.shape)} labels={tuple(test_labels.shape)}"
        )

    feat_dim = train_features.shape[1]

    probe = LinearProbe(
        in_dim=feat_dim,
        num_classes=num_classes,
    )

    train_linear_head_from_features(
        probe=probe,
        train_features=train_features,
        train_labels=train_labels,
        cfg=probe_cfg,
        device=device,
        logger=logger,
    )

    result = evaluate_linear_head_from_features(
        probe=probe,
        test_features=test_features,
        test_labels=test_labels,
        num_classes=num_classes,
        device=device,
        batch_size=int(probe_cfg.get("eval_batch_size", probe_cfg.get("batch_size", 512))),
        class_names=class_names,
    )

    if logger is not None:
        logger.info(
            "Linear probe on CRC-VAL-HE-7K | "
            f"loss={result['probe_loss']:.4f} | "
            f"acc={result['probe_acc']:.4f} | "
            f"macro_f1={result['probe_macro_f1']:.4f} | "
            f"balanced_acc={result['probe_balanced_acc']:.4f} | "
            f"macro_precision={result['probe_macro_precision']:.4f} | "
            f"macro_recall={result['probe_macro_recall']:.4f}"
        )

        logger.info("Linear probe per-class metrics:")
        for class_name, metrics in result["probe_per_class_metrics"].items():
            logger.info(
                f"  {class_name} | "
                f"support={metrics['support']} | "
                f"precision={metrics['precision']:.4f} | "
                f"recall={metrics['recall']:.4f} | "
                f"f1={metrics['f1']:.4f} | "
                f"accuracy={metrics['accuracy']:.4f}"
            )

    return result
