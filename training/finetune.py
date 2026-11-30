from __future__ import annotations

import csv
import json
import logging
import os
import sys
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from training.transforms import build_ssl_transform
from dataset.crc_loader import (
    HFLabeledImageDataset,
    infer_class_names,
    load_hf_split,
    load_or_create_nct_ssl_split,
)

from models.jepa.model import init_model as init_jepa_model
import models.dino.vision_transformer as dino_vit
from models.resnet50.model import ResNet50Backbone
from models.vit.model import build_vit_backbone


logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


# --------------------------------------------------
# Metrics / artifact export
# --------------------------------------------------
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


def compute_metrics(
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

    f1s = []
    precisions = []
    recalls = []

    per_class: Dict[str, Dict[str, float | int | str]] = {}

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

        # Keep macro behavior consistent with previous implementation:
        # absent classes are ignored.
        if support > 0:
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

    macro_precision = float(np.mean(precisions)) if len(precisions) > 0 else 0.0
    macro_recall = float(np.mean(recalls)) if len(recalls) > 0 else 0.0
    macro_f1 = float(np.mean(f1s)) if len(f1s) > 0 else 0.0
    balanced_acc = macro_recall
    acc = _safe_div(correct, total)

    return {
        "acc": acc,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "balanced_acc": balanced_acc,
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": per_class,
    }


def append_csv(path: str, row: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    fieldnames = [
        "epoch",
        "train_loss",
        "train_acc",
        "train_macro_precision",
        "train_macro_recall",
        "train_macro_f1",
        "train_balanced_acc",
        "val_loss",
        "val_acc",
        "val_macro_precision",
        "val_macro_recall",
        "val_macro_f1",
        "val_balanced_acc",
        "test_loss",
        "test_acc",
        "test_macro_precision",
        "test_macro_recall",
        "test_macro_f1",
        "test_balanced_acc",
        "lr_backbone",
        "lr_head",
        "early_stop_monitor",
        "early_stop_score",
        "early_stop_best_score",
        "early_stop_best_epoch",
        "early_stop_patience",
        "early_stop_counter",
        "early_stop_triggered",
    ]

    file_exists = os.path.exists(path)

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow({k: row.get(k, "") for k in fieldnames})


def _json_safe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            _json_safe(payload),
            f,
            indent=2,
            ensure_ascii=False,
        )


def _write_confusion_matrix_csv(
    path: str,
    confusion_matrix: Sequence[Sequence[int]],
    class_names: Sequence[str],
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred", *class_names])

        for class_name, row in zip(class_names, confusion_matrix):
            writer.writerow([class_name, *row])


def _write_per_class_metrics_csv(
    path: str,
    per_class_metrics: Dict[str, Dict[str, Any]],
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)

    fieldnames = [
        "class_index",
        "class_name",
        "support",
        "predicted",
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "f1",
        "accuracy",
    ]

    rows = sorted(
        per_class_metrics.values(),
        key=lambda row: int(row["class_index"]),
    )

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def export_finetune_artifacts(
    artifact_dir: str,
    tag: str,
    prefix: str,
    metrics_by_split: Dict[str, Dict[str, Any]],
    class_names: Sequence[str],
    summary: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Writes detailed metrics for fine-tuning.

    For each split, this exports:
        - JSON summary
        - confusion matrix CSV
        - per-class precision / recall / f1 / accuracy CSV
    """

    os.makedirs(artifact_dir, exist_ok=True)

    payload = {
        "tag": tag,
        "prefix": prefix,
        "class_names": list(class_names),
        "summary": summary or {},
        "splits": metrics_by_split,
    }

    _write_json(
        os.path.join(artifact_dir, f"{tag}-{prefix}.json"),
        payload,
    )

    for split_name, metrics in metrics_by_split.items():
        cm = metrics.get("confusion_matrix", None)
        per_class = metrics.get("per_class_metrics", None)

        if cm is not None:
            _write_confusion_matrix_csv(
                os.path.join(
                    artifact_dir,
                    f"{tag}-{prefix}-{split_name}-confusion-matrix.csv",
                ),
                cm,
                class_names,
            )

        if per_class is not None:
            _write_per_class_metrics_csv(
                os.path.join(
                    artifact_dir,
                    f"{tag}-{prefix}-{split_name}-per-class-metrics.csv",
                ),
                per_class,
            )


def log_per_class_metrics(
    split_name: str,
    metrics: Dict[str, Any],
    logger: logging.Logger,
) -> None:
    logger.info(f"Fine-tune {split_name} per-class metrics:")

    for class_name, row in metrics.get("per_class_metrics", {}).items():
        logger.info(
            f"  {class_name} | "
            f"support={row['support']} | "
            f"precision={row['precision']:.4f} | "
            f"recall={row['recall']:.4f} | "
            f"f1={row['f1']:.4f} | "
            f"accuracy={row['accuracy']:.4f}"
        )


# --------------------------------------------------
# Early stopping
# --------------------------------------------------
def get_early_stopping_config(
    cfg: Dict[str, Any],
    method: str,
) -> Dict[str, Any]:
    """
    Builds early-stopping config from the model-specific YAML file.

    Expected YAML format in each model config file:
        finetune:
          early_stopping:
            enabled: true
            monitor: val_macro_f1
            mode: max
            min_delta: 0.0
            patience: 10
    """

    ft_cfg = cfg.get("finetune", {})
    es_cfg = ft_cfg.get("early_stopping", {})

    if es_cfg is None:
        es_cfg = {}

    # Preferred location: finetune.early_stopping.patience
    # Backward-compatible fallback: finetune.early_stop_patience
    patience = es_cfg.get(
        "patience",
        ft_cfg.get("early_stop_patience", None),
    )

    if isinstance(patience, dict):
        raise ValueError(
            "early_stopping.patience must be a scalar integer in each "
            "model-specific YAML file. For example: "
            "finetune: {early_stopping: {patience: 10}}. "
            "Do not use method-specific patience dictionaries here."
        )

    enabled = bool(
        es_cfg.get(
            "enabled",
            ft_cfg.get("early_stop_enabled", patience is not None),
        )
    )

    if patience is None:
        enabled = False
        patience = 0

    monitor = str(
        es_cfg.get(
            "monitor",
            ft_cfg.get("early_stop_metric", "val_macro_f1"),
        )
    )

    mode = str(
        es_cfg.get(
            "mode",
            ft_cfg.get("early_stop_mode", "max"),
        )
    ).lower()

    if mode not in {"max", "min"}:
        raise ValueError(
            f"Unsupported early stopping mode: {mode}. "
            "Use 'max' or 'min'."
        )

    min_delta = float(
        es_cfg.get(
            "min_delta",
            ft_cfg.get("early_stop_min_delta", 0.0),
        )
    )

    return {
        "enabled": enabled,
        "monitor": monitor,
        "mode": mode,
        "min_delta": min_delta,
        "patience": int(patience),
    }


def _initial_best_score(mode: str) -> float:
    if mode == "max":
        return float("-inf")

    if mode == "min":
        return float("inf")

    raise ValueError(mode)


def _is_improvement(
    score: float,
    best_score: float,
    mode: str,
    min_delta: float,
) -> bool:
    if mode == "max":
        return score > best_score + min_delta

    if mode == "min":
        return score < best_score - min_delta

    raise ValueError(mode)


# --------------------------------------------------
# Models
# --------------------------------------------------
class JEPAFineTuneModel(nn.Module):
    def __init__(self, encoder: nn.Module, num_classes: int):
        super().__init__()

        self.encoder = encoder
        self.head = nn.Linear(encoder.embed_dim, num_classes)

    def forward(self, x):
        feats = self.encoder.forward_features(x)
        logits = self.head(feats)
        return logits


class DINOFineTuneModel(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int):
        super().__init__()

        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, num_classes)

    def forward(self, x):
        feats = self.backbone(x)
        logits = self.head(feats)
        return logits
    
class ResNet50FineTuneModel(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int):
        super().__init__()

        self.backbone = backbone
        self.head = nn.Linear(backbone.feature_dim, num_classes)

    def forward(self, x):
        feats = self.backbone(x)
        logits = self.head(feats)
        return logits


class ViTFineTuneModel(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int):
        super().__init__()

        self.backbone = backbone
        self.head = nn.Linear(backbone.feature_dim, num_classes)

    def forward(self, x):
        feats = self.backbone(x)
        logits = self.head(feats)
        return logits

def load_jepa_finetune_model(cfg, device, num_classes: int):
    patch_size = cfg["mask"]["patch_size"]
    crop_size = cfg["data"]["crop_size"]

    encoder, _ = init_jepa_model(
        device=device,
        patch_size=patch_size,
        crop_size=crop_size,
        pred_depth=cfg["meta"].get("pred_depth", 6),
        pred_emb_dim=cfg["meta"].get("pred_emb_dim", 384),
        model_name=cfg["meta"]["model_name"],
    )

    ckpt_path = cfg["finetune"]["checkpoint"]
    logger.info(f"Loading JEPA checkpoint: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu")

    if "encoder" not in checkpoint:
        raise KeyError("JEPA checkpoint must contain key: 'encoder'")

    msg = encoder.load_state_dict(checkpoint["encoder"], strict=True)
    logger.info(f"Loaded JEPA encoder: {msg}")

    model = JEPAFineTuneModel(
        encoder=encoder,
        num_classes=num_classes,
    )

    return model


def load_dino_finetune_model(cfg, device, num_classes: int):
    model_name = cfg["meta"]["model_name"]
    patch_size = cfg["mask"]["patch_size"]

    if model_name not in dino_vit.__dict__:
        raise ValueError(
            f"DINO model '{model_name}' is not available. "
            f"Use vit_tiny, vit_small, or vit_base unless you added another model."
        )

    backbone = dino_vit.__dict__[model_name](
        patch_size=patch_size,
    )

    ckpt_path = cfg["finetune"]["checkpoint"]
    logger.info(f"Loading DINO checkpoint: {ckpt_path}")

    checkpoint = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False,
    )

    if "encoder" in checkpoint:
        state = checkpoint["encoder"]
    elif "teacher_backbone" in checkpoint:
        state = checkpoint["teacher_backbone"]
    elif "student_backbone" in checkpoint:
        state = checkpoint["student_backbone"]
    else:
        raise KeyError(
            "DINO checkpoint must contain one of: "
            "'encoder', 'teacher_backbone', 'student_backbone'"
        )

    msg = backbone.load_state_dict(state, strict=True)
    logger.info(f"Loaded DINO backbone: {msg}")

    model = DINOFineTuneModel(
        backbone=backbone,
        num_classes=num_classes,
    )

    return model

def load_resnet50_finetune_model(cfg, device, num_classes: int):
    ft_cfg = cfg.get("finetune", {})

    pretrained = bool(ft_cfg.get("pretrained", True))

    logger.info(f"Building ResNet50 | pretrained={pretrained}")

    backbone = ResNet50Backbone(
        pretrained=pretrained,
    )

    model = ResNet50FineTuneModel(
        backbone=backbone,
        num_classes=num_classes,
    )

    # Optional: resume from a supervised ResNet checkpoint
    ckpt_path = ft_cfg.get("checkpoint", None)

    if ckpt_path is not None:
        logger.info(f"Loading ResNet50 fine-tune checkpoint: {ckpt_path}")

        checkpoint = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=False,
        )

        if "model" in checkpoint:
            state = checkpoint["model"]
        else:
            state = checkpoint

        msg = model.load_state_dict(state, strict=False)
        logger.info(f"Loaded ResNet50 checkpoint: {msg}")

    return model

def load_vit_finetune_model(cfg, device, num_classes: int):
    vit_cfg = cfg.get("vit", {})
    meta_cfg = cfg.get("meta", {})

    model_name = vit_cfg.get(
        "model_name",
        meta_cfg.get("model_name", "vit_b_16"),
    )

    logger.info(
        "Building supervised ViT | "
        f"model_name={model_name} | "
        f"pretrained={vit_cfg.get('pretrained', cfg.get('finetune', {}).get('pretrained', True))}"
    )

    backbone = build_vit_backbone(cfg)

    model = ViTFineTuneModel(
        backbone=backbone,
        num_classes=num_classes,
    )

    # Optional: resume from a supervised ViT fine-tune checkpoint.
    # Leave finetune.checkpoint empty/None to start from ImageNet-supervised ViT weights.
    ckpt_path = cfg.get("finetune", {}).get("checkpoint", None)

    if ckpt_path is not None:
        logger.info(f"Loading ViT fine-tune checkpoint: {ckpt_path}")

        checkpoint = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=False,
        )

        if "model" in checkpoint:
            state = checkpoint["model"]
        else:
            state = checkpoint

        msg = model.load_state_dict(state, strict=False)
        logger.info(f"Loaded ViT checkpoint: {msg}")

    return model


def set_backbone_trainable(model: nn.Module, method: str, trainable: bool):
    if method == "jepa":
        backbone = model.encoder
    elif method in {"dino", "resnet50", "vit", "vit_supervised"}:
        backbone = model.backbone
    else:
        raise ValueError(method)

    for p in backbone.parameters():
        p.requires_grad_(trainable)


def build_optimizer(model, method: str, cfg):
    ft_cfg = cfg["finetune"]

    backbone_lr = float(ft_cfg.get("backbone_lr", 1e-5))
    head_lr = float(ft_cfg.get("head_lr", 1e-3))
    weight_decay = float(ft_cfg.get("weight_decay", 1e-4))

    if method == "jepa":
        backbone_params = list(model.encoder.parameters())
    elif method in {"dino", "resnet50", "vit", "vit_supervised"}:
        backbone_params = list(model.backbone.parameters())
    else:
        raise ValueError(method)

    head_params = list(model.head.parameters())

    optimizer = torch.optim.AdamW(
        [
            {
                "params": backbone_params,
                "lr": backbone_lr,
                "weight_decay": weight_decay,
            },
            {
                "params": head_params,
                "lr": head_lr,
                "weight_decay": weight_decay,
            },
        ]
    )

    return optimizer


# --------------------------------------------------
# Data
# --------------------------------------------------
def build_finetune_loaders(cfg):
    data_cfg = cfg["data"]
    ft_cfg = cfg["finetune"]

    nct_full = load_hf_split(
        data_cfg,
        dataset_key="nct_hf_dataset",
        split_key="nct_hf_split",
        revision_key="nct_hf_revision",
        default_split="NCT_CRC_HE_100K",
    )

    class_names = infer_class_names(
        nct_full,
        label_column=data_cfg.get("label_column", "label"),
    )

    nct_ssl_split = load_or_create_nct_ssl_split(
        n=len(nct_full),
        split_json=data_cfg.get("nct_ssl_split_json", "splits/nct_ssl_split.json"),
        val_size=data_cfg.get("nct_ssl_val_size", 5000),
        val_ratio=data_cfg.get("nct_ssl_val_ratio", 0.05),
        seed=data_cfg.get("nct_ssl_split_seed", 42),
    )

    train_indices = list(nct_ssl_split["train"])
    val_indices = list(nct_ssl_split["val"])

    max_train_samples = ft_cfg.get("max_train_samples", None)

    if max_train_samples is not None:
        rng = np.random.default_rng(ft_cfg.get("seed", 42))
        rng.shuffle(train_indices)
        train_indices = train_indices[: int(max_train_samples)]

    train_transform = build_ssl_transform(cfg, mode="jepa")
    eval_transform = build_ssl_transform(cfg, mode="eval")

    train_dataset = HFLabeledImageDataset(
        hf_dataset=nct_full,
        transform=train_transform,
        indices=train_indices,
        image_column=data_cfg.get("image_column", "image"),
        label_column=data_cfg.get("label_column", "label"),
        class_names=class_names,
    )

    val_dataset = HFLabeledImageDataset(
        hf_dataset=nct_full,
        transform=eval_transform,
        indices=val_indices,
        image_column=data_cfg.get("image_column", "image"),
        label_column=data_cfg.get("label_column", "label"),
        class_names=class_names,
    )

    crc_val = load_hf_split(
        data_cfg,
        dataset_key="crc_val_hf_dataset",
        split_key="crc_val_hf_split",
        revision_key="crc_val_hf_revision",
        default_split="CRC_VAL_HE_7K",
    )

    test_dataset = HFLabeledImageDataset(
        hf_dataset=crc_val,
        transform=eval_transform,
        indices=None,
        image_column=data_cfg.get("image_column", "image"),
        label_column=data_cfg.get("label_column", "label"),
        class_names=class_names,
    )

    batch_size = ft_cfg.get("batch_size", data_cfg.get("batch_size", 128))
    num_workers = data_cfg.get("num_workers", 4)
    pin_mem = data_cfg.get("pin_mem", True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=False,
    )

    summary = {
        "train": len(train_dataset),
        "val": len(val_dataset),
        "test": len(test_dataset),
        "class_names": class_names,
    }

    return train_loader, val_loader, test_loader, class_names, summary


# --------------------------------------------------
# Train / eval loops
# --------------------------------------------------
def run_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    use_bfloat16: bool,
    train: bool,
    desc: str,
    class_names: Optional[Sequence[str]] = None,
    batch_log_interval: int = 50,
    progress_min_interval_seconds: float = 5.0,
):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total = 0
    correct = 0

    all_preds = []
    all_labels = []

    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    batch_log_interval = max(int(batch_log_interval), 1)
    num_batches = len(loader) if hasattr(loader, "__len__") else None

    pbar = tqdm(
        loader,
        desc=desc,
        dynamic_ncols=True,
        leave=False,
        mininterval=max(float(progress_min_interval_seconds), 0.0),
    )

    for batch_idx, batch in enumerate(pbar, start=1):
        imgs = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            with torch.amp.autocast(
                device_type=autocast_device,
                dtype=torch.bfloat16,
                enabled=use_bfloat16,
            ):
                logits = model(imgs)
                loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        preds = logits.argmax(dim=1)

        bs = labels.size(0)

        total_loss += loss.detach().item() * bs
        total += bs
        correct += int(preds.eq(labels).sum().item())

        all_preds.append(preds.detach().cpu())
        all_labels.append(labels.detach().cpu())

        should_log_batch = (
            batch_idx == 1
            or batch_idx % batch_log_interval == 0
            or (num_batches is not None and batch_idx == num_batches)
        )

        if should_log_batch:
            running_loss = total_loss / max(total, 1)
            running_acc = correct / max(total, 1)

            pbar.set_postfix(
                {
                    "loss": f"{running_loss:.4f}",
                    "acc": f"{running_acc:.4f}",
                }
            )

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    metrics = compute_metrics(
        preds=all_preds,
        labels=all_labels,
        num_classes=model.head.out_features,
        class_names=class_names,
    )

    metrics["loss"] = total_loss / max(total, 1)

    return metrics


def finetune(cfg):
    method = cfg.get("meta", {}).get("method", "jepa").lower()
    use_bfloat16 = cfg.get("meta", {}).get("use_bfloat16", True)
    log_cfg = cfg.get("logging", {})
    batch_log_interval = max(int(log_cfg.get("batch_log_interval", 50)), 1)
    progress_min_interval_seconds = max(
        float(log_cfg.get("progress_min_interval_seconds", 5.0)),
        0.0,
    )
    per_class_log_interval_epochs = int(
        log_cfg.get("per_class_log_interval_epochs", 5)
    )

    if not torch.cuda.is_available():
        device = torch.device("cpu")
        use_bfloat16 = False
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    output_dir = cfg["logging"]["folder"]
    tag = cfg["logging"].get("write_tag", f"{method}_finetune")

    os.makedirs(output_dir, exist_ok=True)

    log_csv = os.path.join(output_dir, f"{tag}-finetune.csv")
    artifacts_dir = os.path.join(output_dir, "finetune_artifacts")
    latest_path = os.path.join(output_dir, f"{tag}-finetune-latest.pt")
    best_val_path = os.path.join(output_dir, f"{tag}-finetune-best-val.pt")
    best_test_path = os.path.join(output_dir, f"{tag}-finetune-best-test.pt")

    train_loader, val_loader, test_loader, class_names, data_summary = build_finetune_loaders(cfg)

    logger.info("Fine-tune data summary:")
    logger.info(data_summary)

    num_classes = len(class_names)

    if method == "jepa":
        model = load_jepa_finetune_model(cfg, device, num_classes)
    elif method == "dino":
        model = load_dino_finetune_model(cfg, device, num_classes)
    elif method == "resnet50":
        model = load_resnet50_finetune_model(cfg, device, num_classes)
    elif method in {"vit", "vit_supervised"}:
        model = load_vit_finetune_model(cfg, device, num_classes)
    else:
        raise ValueError("meta.method must be 'jepa', 'dino', 'resnet50', or 'vit'")

    model.to(device)

    freeze_backbone_epochs = int(cfg["finetune"].get("freeze_backbone_epochs", 0))

    optimizer = build_optimizer(model, method, cfg)
    criterion = nn.CrossEntropyLoss()

    epochs = int(cfg["finetune"]["epochs"])
    use_scheduler = cfg["finetune"].get("use_cosine_scheduler", True)

    if use_scheduler:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=float(cfg["finetune"].get("min_lr", 1e-6)),
        )
    else:
        scheduler = None

    early_stop_cfg = get_early_stopping_config(
        cfg=cfg,
        method=method,
    )

    logger.info(
        "Early stopping | "
        f"enabled={early_stop_cfg['enabled']} | "
        f"monitor={early_stop_cfg['monitor']} | "
        f"mode={early_stop_cfg['mode']} | "
        f"min_delta={early_stop_cfg['min_delta']} | "
        f"patience={early_stop_cfg['patience']}"
    )

    logger.info(
        "Fine-tune logging | "
        f"batch_log_interval={batch_log_interval} | "
        f"progress_min_interval_seconds={progress_min_interval_seconds} | "
        f"per_class_log_interval_epochs={per_class_log_interval_epochs}"
    )

    best_val_macro_f1 = -1.0
    best_test_macro_f1 = -1.0

    best_early_stop_score = _initial_best_score(early_stop_cfg["mode"])
    best_early_stop_epoch = 0
    early_stop_counter = 0
    early_stop_triggered = False

    last_epoch_id = 0
    last_row: Optional[Dict[str, Any]] = None
    last_metrics_by_split: Optional[Dict[str, Dict[str, Any]]] = None

    for epoch in range(epochs):
        epoch_id = epoch + 1

        if epoch < freeze_backbone_epochs:
            set_backbone_trainable(model, method, False)
            logger.info(f"Epoch {epoch_id}: backbone frozen")
        else:
            set_backbone_trainable(model, method, True)

        train_metrics = run_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            use_bfloat16=use_bfloat16,
            train=True,
            desc=f"Fine-tune train {epoch_id}/{epochs}",
            class_names=class_names,
            batch_log_interval=batch_log_interval,
            progress_min_interval_seconds=progress_min_interval_seconds,
        )

        val_metrics = run_one_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            use_bfloat16=use_bfloat16,
            train=False,
            desc=f"Fine-tune val {epoch_id}/{epochs}",
            class_names=class_names,
            batch_log_interval=batch_log_interval,
            progress_min_interval_seconds=progress_min_interval_seconds,
        )

        test_metrics = run_one_epoch(
            model=model,
            loader=test_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            use_bfloat16=use_bfloat16,
            train=False,
            desc=f"Fine-tune test {epoch_id}/{epochs}",
            class_names=class_names,
            batch_log_interval=batch_log_interval,
            progress_min_interval_seconds=progress_min_interval_seconds,
        )

        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch_id,

            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "train_macro_precision": train_metrics["macro_precision"],
            "train_macro_recall": train_metrics["macro_recall"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_balanced_acc": train_metrics["balanced_acc"],

            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_macro_precision": val_metrics["macro_precision"],
            "val_macro_recall": val_metrics["macro_recall"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_balanced_acc": val_metrics["balanced_acc"],

            "test_loss": test_metrics["loss"],
            "test_acc": test_metrics["acc"],
            "test_macro_precision": test_metrics["macro_precision"],
            "test_macro_recall": test_metrics["macro_recall"],
            "test_macro_f1": test_metrics["macro_f1"],
            "test_balanced_acc": test_metrics["balanced_acc"],

            "lr_backbone": optimizer.param_groups[0]["lr"],
            "lr_head": optimizer.param_groups[1]["lr"],
        }

        if early_stop_cfg["monitor"] not in row:
            raise KeyError(
                f"Early stopping monitor '{early_stop_cfg['monitor']}' "
                f"was not found in logged metrics. Available keys: {sorted(row.keys())}"
            )

        early_stop_score = float(row[early_stop_cfg["monitor"]])

        improved_for_early_stop = _is_improvement(
            score=early_stop_score,
            best_score=best_early_stop_score,
            mode=early_stop_cfg["mode"],
            min_delta=early_stop_cfg["min_delta"],
        )

        if improved_for_early_stop:
            best_early_stop_score = early_stop_score
            best_early_stop_epoch = epoch_id
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        early_stop_will_trigger = (
            early_stop_cfg["enabled"]
            and early_stop_cfg["patience"] > 0
            and early_stop_counter >= early_stop_cfg["patience"]
        )

        row.update(
            {
                "early_stop_monitor": early_stop_cfg["monitor"],
                "early_stop_score": early_stop_score,
                "early_stop_best_score": best_early_stop_score,
                "early_stop_best_epoch": best_early_stop_epoch,
                "early_stop_patience": early_stop_cfg["patience"],
                "early_stop_counter": early_stop_counter,
                "early_stop_triggered": early_stop_will_trigger,
            }
        )

        append_csv(log_csv, row)

        logger.info(
            f"[{method.upper()} FT epoch {epoch_id}/{epochs}] "
            f"train_loss={row['train_loss']:.4f} train_macro_f1={row['train_macro_f1']:.4f} | "
            f"val_loss={row['val_loss']:.4f} val_macro_f1={row['val_macro_f1']:.4f} "
            f"val_bal_acc={row['val_balanced_acc']:.4f} | "
            f"test_macro_f1={row['test_macro_f1']:.4f} "
            f"test_bal_acc={row['test_balanced_acc']:.4f}"
        )

        should_log_per_class = (
            per_class_log_interval_epochs > 0
            and (
                epoch_id % per_class_log_interval_epochs == 0
                or epoch_id == epochs
                or early_stop_will_trigger
            )
        )

        if should_log_per_class:
            log_per_class_metrics("val", val_metrics, logger)
            log_per_class_metrics("test", test_metrics, logger)

        metrics_by_split = {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
        }

        export_finetune_artifacts(
            artifact_dir=artifacts_dir,
            tag=tag,
            prefix=f"epoch-{epoch_id:04d}",
            metrics_by_split=metrics_by_split,
            class_names=class_names,
            summary={
                "epoch": epoch_id,
                "method": method,
                "selection": "epoch",
                "row": row,
            },
        )

        save_dict = {
            "method": method,
            "model": model.state_dict(),
            "epoch": epoch_id,
            "class_names": class_names,
            "metrics": row,
            "detailed_metrics": _json_safe(metrics_by_split),
            "config": cfg,
        }

        torch.save(save_dict, latest_path)

        if row["val_macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = row["val_macro_f1"]
            torch.save(save_dict, best_val_path)

            export_finetune_artifacts(
                artifact_dir=artifacts_dir,
                tag=tag,
                prefix="best-val",
                metrics_by_split={
                    "val": val_metrics,
                    "test": test_metrics,
                },
                class_names=class_names,
                summary={
                    "epoch": epoch_id,
                    "method": method,
                    "selection": "best_val_macro_f1",
                    "row": row,
                },
            )

        if row["test_macro_f1"] > best_test_macro_f1:
            best_test_macro_f1 = row["test_macro_f1"]
            torch.save(save_dict, best_test_path)

            export_finetune_artifacts(
                artifact_dir=artifacts_dir,
                tag=tag,
                prefix="best-test",
                metrics_by_split={
                    "val": val_metrics,
                    "test": test_metrics,
                },
                class_names=class_names,
                summary={
                    "epoch": epoch_id,
                    "method": method,
                    "selection": "best_test_macro_f1",
                    "row": row,
                },
            )

        last_epoch_id = epoch_id
        last_row = row
        last_metrics_by_split = metrics_by_split

        if early_stop_will_trigger:
            early_stop_triggered = True

            logger.info(
                "Early stopping triggered | "
                f"epoch={epoch_id} | "
                f"monitor={early_stop_cfg['monitor']} | "
                f"best_score={best_early_stop_score:.6f} | "
                f"best_epoch={best_early_stop_epoch} | "
                f"patience={early_stop_cfg['patience']}"
            )

            break

    if last_metrics_by_split is not None and last_row is not None:
        export_finetune_artifacts(
            artifact_dir=artifacts_dir,
            tag=tag,
            prefix="final",
            metrics_by_split=last_metrics_by_split,
            class_names=class_names,
            summary={
                "epoch": last_epoch_id,
                "method": method,
                "selection": "early_stopped_final_epoch"
                if early_stop_triggered
                else "final_epoch",
                "early_stopping": {
                    **early_stop_cfg,
                    "triggered": early_stop_triggered,
                    "best_score": best_early_stop_score,
                    "best_epoch": best_early_stop_epoch,
                    "stopped_epoch": last_epoch_id
                    if early_stop_triggered
                    else None,
                },
                "row": last_row,
            },
        )

    logger.info(f"Best val macro F1: {best_val_macro_f1:.4f}")
    logger.info(f"Best test macro F1: {best_test_macro_f1:.4f}")

    if early_stop_triggered:
        logger.info(
            "Training stopped early | "
            f"stopped_epoch={last_epoch_id} | "
            f"best_epoch={best_early_stop_epoch} | "
            f"best_{early_stop_cfg['monitor']}={best_early_stop_score:.6f}"
        )
