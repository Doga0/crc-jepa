from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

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


def compute_macro_f1_and_balanced_accuracy(
    preds: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> Tuple[float, float]:
    """
    Computes:
        - macro F1
        - balanced accuracy

    Does not require sklearn.
    """

    preds = preds.cpu()
    labels = labels.cpu()

    f1s = []
    recalls = []

    for c in range(num_classes):
        pred_c = preds == c
        label_c = labels == c

        support = label_c.sum().item()

        if support == 0:
            continue

        tp = (pred_c & label_c).sum().item()
        fp = (pred_c & (~label_c)).sum().item()
        fn = ((~pred_c) & label_c).sum().item()

        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)

        f1 = 2.0 * precision * recall / (precision + recall + 1e-12)

        f1s.append(f1)
        recalls.append(recall)

    macro_f1 = float(np.mean(f1s)) if len(f1s) > 0 else 0.0
    balanced_acc = float(np.mean(recalls)) if len(recalls) > 0 else 0.0

    return macro_f1, balanced_acc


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
) -> Dict[str, float]:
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

    macro_f1, balanced_acc = compute_macro_f1_and_balanced_accuracy(
        preds=all_preds,
        labels=all_labels,
        num_classes=num_classes,
    )

    return {
        "probe_loss": total_loss / max(total, 1),
        "probe_acc": correct / max(total, 1),
        "probe_macro_f1": macro_f1,
        "probe_balanced_acc": balanced_acc,
    }


def train_and_eval_linear_probe(
    encoder: nn.Module,
    probe_train_loader: DataLoader,
    probe_test_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    args: Dict[str, Any],
    logger=None,
) -> Dict[str, float]:
    """
    Main function called from pretrain.py.

    Flow:
        1. Freeze encoder.
        2. Extract train features from NCT labeled train.
        3. Extract test features from CRC-VAL-HE-7K.
        4. Train linear head.
        5. Evaluate macro F1 / balanced accuracy / acc / loss.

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
    )

    if logger is not None:
        logger.info(
            "Linear probe on CRC-VAL-HE-7K | "
            f"loss={result['probe_loss']:.4f} | "
            f"acc={result['probe_acc']:.4f} | "
            f"macro_f1={result['probe_macro_f1']:.4f} | "
            f"balanced_acc={result['probe_balanced_acc']:.4f}"
        )

    return result