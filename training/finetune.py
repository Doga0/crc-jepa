from __future__ import annotations

import csv
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from datasets import load_dataset
import torchvision.models as tv_models

from training.transforms import build_ssl_transform
from dataset.crc_loader import (
    HFLabeledImageDataset,
    infer_class_names,
    load_or_create_nct_ssl_split,
)

from models.jepa.model import init_model as init_jepa_model
import models.dino.vision_transformer as dino_vit
from models.resnet50.model import ResNet50Backbone


logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


# --------------------------------------------------
# Metrics
# --------------------------------------------------
def compute_metrics(
    preds: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> Dict[str, float]:
    preds = preds.cpu()
    labels = labels.cpu()

    acc = (preds == labels).float().mean().item()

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

    return {
        "acc": acc,
        "macro_f1": macro_f1,
        "balanced_acc": balanced_acc,
    }


def append_csv(path: str, row: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    fieldnames = [
        "epoch",
        "train_loss",
        "train_acc",
        "train_macro_f1",
        "train_balanced_acc",
        "val_loss",
        "val_acc",
        "val_macro_f1",
        "val_balanced_acc",
        "test_loss",
        "test_acc",
        "test_macro_f1",
        "test_balanced_acc",
        "lr_backbone",
        "lr_head",
    ]

    file_exists = os.path.exists(path)

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow({k: row.get(k, "") for k in fieldnames})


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

def set_backbone_trainable(model: nn.Module, method: str, trainable: bool):
    if method == "jepa":
        backbone = model.encoder
    elif method in {"dino", "resnet50"}:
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
    elif method in {"dino", "resnet50"}:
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

    nct_dataset_name = data_cfg.get("nct_hf_dataset", "1aurent/NCT-CRC-HE")
    nct_split_name = data_cfg.get("nct_hf_split", "NCT_CRC_HE_100K")

    nct_full = load_dataset(
        nct_dataset_name,
        split=nct_split_name,
        cache_dir=data_cfg.get("cache_dir", None),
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

    crc_val = load_dataset(
        data_cfg.get("crc_val_hf_dataset", "1aurent/NCT-CRC-HE"),
        split=data_cfg.get("crc_val_hf_split", "CRC_VAL_HE_7K"),
        cache_dir=data_cfg.get("cache_dir", None),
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
):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total = 0

    all_preds = []
    all_labels = []

    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    pbar = tqdm(
        loader,
        desc=desc,
        dynamic_ncols=True,
        leave=False,
    )

    for batch in pbar:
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

        all_preds.append(preds.detach().cpu())
        all_labels.append(labels.detach().cpu())

        running_loss = total_loss / max(total, 1)
        running_acc = (
            torch.cat(all_preds).eq(torch.cat(all_labels)).float().mean().item()
            if len(all_preds) > 0
            else 0.0
        )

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
    )

    metrics["loss"] = total_loss / max(total, 1)

    return metrics


def finetune(cfg):
    method = cfg.get("meta", {}).get("method", "jepa").lower()
    use_bfloat16 = cfg.get("meta", {}).get("use_bfloat16", True)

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
    else:
        raise ValueError("meta.method must be 'jepa' or 'dino' or 'resnet50'")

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

    best_val_macro_f1 = -1.0
    best_test_macro_f1 = -1.0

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
        )

        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch_id,

            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_balanced_acc": train_metrics["balanced_acc"],

            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_balanced_acc": val_metrics["balanced_acc"],

            "test_loss": test_metrics["loss"],
            "test_acc": test_metrics["acc"],
            "test_macro_f1": test_metrics["macro_f1"],
            "test_balanced_acc": test_metrics["balanced_acc"],

            "lr_backbone": optimizer.param_groups[0]["lr"],
            "lr_head": optimizer.param_groups[1]["lr"],
        }

        append_csv(log_csv, row)

        logger.info(
            f"[{method.upper()} FT epoch {epoch_id}/{epochs}] "
            f"train_loss={row['train_loss']:.4f} train_macro_f1={row['train_macro_f1']:.4f} | "
            f"val_loss={row['val_loss']:.4f} val_macro_f1={row['val_macro_f1']:.4f} "
            f"val_bal_acc={row['val_balanced_acc']:.4f} | "
            f"test_macro_f1={row['test_macro_f1']:.4f} "
            f"test_bal_acc={row['test_balanced_acc']:.4f}"
        )

        save_dict = {
            "method": method,
            "model": model.state_dict(),
            "epoch": epoch_id,
            "class_names": class_names,
            "metrics": row,
            "config": cfg,
        }

        torch.save(save_dict, latest_path)

        if row["val_macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = row["val_macro_f1"]
            torch.save(save_dict, best_val_path)

        if row["test_macro_f1"] > best_test_macro_f1:
            best_test_macro_f1 = row["test_macro_f1"]
            torch.save(save_dict, best_test_path)

    logger.info(f"Best val macro F1: {best_val_macro_f1:.4f}")
    logger.info(f"Best test macro F1: {best_test_macro_f1:.4f}")