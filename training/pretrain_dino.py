from __future__ import annotations

import copy
import csv
import json
import logging
import math
import os
import pprint
import sys
import yaml

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from dataset.crc_loader import make_crc_ssl_and_probe_loaders
from training.linear_probe import train_and_eval_linear_probe
from training.logging import AverageMeter, gpu_timer
from models.dino.model import *


# --
log_timings = True
log_freq = 10
checkpoint_freq = 50
# --

_GLOBAL_SEED = 0
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


# --------------------------------------------------
# Shared CSV logger
# --------------------------------------------------
def append_epoch_metrics_csv(path: str, row: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    fieldnames = [
        "epoch",
        "train_ssl_loss",
        "val_ssl_loss_nct",
        "val_ssl_loss_tcga",
        "val_ssl_loss_combined",
        "probe_macro_f1",
        "probe_balanced_acc",
        "probe_macro_precision",
        "probe_macro_recall",
        "probe_acc",
        "probe_loss",
    ]

    file_exists = os.path.exists(path)

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        clean_row = {k: row.get(k, "") for k in fieldnames}
        writer.writerow(clean_row)



def _json_safe(obj):
    """Converts torch/numpy values to plain Python values for JSON export."""

    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()

    return obj


def save_linear_probe_artifacts(
    folder: str,
    tag: str,
    split_name: str,
    result: dict,
    class_names: list[str],
    logger=None,
) -> None:
    """
    Saves detailed linear-probe outputs for best/final/epoch checkpoints.

    Files:
        - <tag>-<split_name>.json
        - <tag>-<split_name>-confusion-matrix.csv
        - <tag>-<split_name>-per-class-metrics.csv

    Confusion matrix convention:
        rows    = true labels
        columns = predicted labels
    """

    cm = result.get("probe_confusion_matrix")
    per_class = result.get("probe_per_class_metrics")

    if cm is None or per_class is None:
        return

    artifact_dir = os.path.join(folder, "linear_probe_artifacts")
    os.makedirs(artifact_dir, exist_ok=True)

    base_path = os.path.join(artifact_dir, f"{tag}-{split_name}")

    payload = {
        "split_name": split_name,
        "class_names": class_names,
        "summary": {
            "probe_loss": result.get("probe_loss"),
            "probe_acc": result.get("probe_acc"),
            "probe_macro_f1": result.get("probe_macro_f1"),
            "probe_balanced_acc": result.get("probe_balanced_acc"),
            "probe_macro_precision": result.get("probe_macro_precision"),
            "probe_macro_recall": result.get("probe_macro_recall"),
        },
        "confusion_matrix": cm,
        "per_class_metrics": per_class,
    }

    with open(base_path + ".json", "w", encoding="utf-8") as f:
        json.dump(_json_safe(payload), f, indent=2, ensure_ascii=False)

    with open(base_path + "-confusion-matrix.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred", *class_names])

        for i, row in enumerate(cm):
            class_name = class_names[i] if i < len(class_names) else str(i)
            writer.writerow([class_name, *row])

    metric_fields = [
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

    with open(base_path + "-per-class-metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=metric_fields)
        writer.writeheader()

        for i, class_name in enumerate(class_names):
            metrics = per_class.get(class_name, per_class.get(str(i), {}))
            row = {k: metrics.get(k, "") for k in metric_fields}
            row["class_index"] = metrics.get("class_index", i)
            row["class_name"] = metrics.get("class_name", class_name)
            writer.writerow(row)

    if logger is not None:
        logger.info(
            f"Saved DINO linear-probe artifacts: {base_path}.json, "
            f"{base_path}-confusion-matrix.csv, "
            f"{base_path}-per-class-metrics.csv"
        )


# --------------------------------------------------
# Schedules / optimizer helpers
# --------------------------------------------------
def cosine_scheduler(
    base_value,
    final_value,
    epochs,
    niter_per_ep,
    warmup_epochs=0,
    start_warmup_value=0,
):
    warmup_schedule = np.array([])

    warmup_iters = warmup_epochs * niter_per_ep

    if warmup_epochs > 0:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

    iters = np.arange(epochs * niter_per_ep - warmup_iters)

    schedule = final_value + 0.5 * (base_value - final_value) * (
        1 + np.cos(np.pi * iters / len(iters))
    )

    schedule = np.concatenate((warmup_schedule, schedule))

    assert len(schedule) == epochs * niter_per_ep

    return schedule


def get_params_groups(model):
    regularized = []
    not_regularized = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)

    return [
        {"params": regularized},
        {"params": not_regularized, "weight_decay": 0.0},
    ]


def clip_gradients(model, clip):
    norms = []

    for name, p in model.named_parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            norms.append(param_norm.item())

            clip_coef = clip / (param_norm + 1e-6)

            if clip_coef < 1:
                p.grad.data.mul_(clip_coef)

    return norms


def cancel_gradients_last_layer(epoch, model, freeze_last_layer):
    if epoch >= freeze_last_layer:
        return

    for name, p in model.named_parameters():
        if "last_layer" in name:
            p.grad = None


# --------------------------------------------------
# DINO model wrappers
# --------------------------------------------------



# --------------------------------------------------
# DINO validation
# --------------------------------------------------
@torch.no_grad()
def evaluate_dino_loss(
    student,
    teacher,
    dino_loss,
    loader,
    device,
    epoch,
    use_bfloat16,
):
    student.eval()
    teacher.eval()

    total_loss = 0.0
    total_images = 0

    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    for images in loader:
        images = [im.to(device, non_blocking=True) for im in images]

        with torch.amp.autocast(
            device_type=autocast_device,
            dtype=torch.bfloat16,
            enabled=use_bfloat16,
        ):
            teacher_output = teacher(images[:2])
            student_output = student(images)

            loss = dino_loss(
                student_output=student_output,
                teacher_output=teacher_output,
                epoch=epoch,
                update_center=False,
            )

        bs = images[0].size(0)

        total_loss += loss.item() * bs
        total_images += bs

    return total_loss / max(total_images, 1), total_images


# --------------------------------------------------
# Main DINO pretraining
# --------------------------------------------------
def pretrain(args, resume_preempt=False):
    use_bfloat16 = args["meta"].get("use_bfloat16", True)

    if not torch.cuda.is_available():
        device = torch.device("cpu")
        use_bfloat16 = False
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    batch_size = args["data"]["batch_size"]
    pin_mem = args["data"]["pin_mem"]
    num_workers = args["data"]["num_workers"]

    num_epochs = args["optimization"]["epochs"]
    warmup = args["optimization"]["warmup"]
    lr = args["optimization"]["lr"]
    start_lr = args["optimization"].get("start_lr", 0.0)
    final_lr = args["optimization"]["final_lr"]
    wd = float(args["optimization"]["weight_decay"])
    final_wd = float(args["optimization"]["final_weight_decay"])
    method = args.get("meta", {}).get("method", "dino")

    dino_cfg = args.get("dino", {})

    folder = args["logging"]["folder"]
    tag = args["logging"].get("write_tag", "dino")

    os.makedirs(folder, exist_ok=True)

    with open(os.path.join(folder, "params-dino.yaml"), "w") as f:
        yaml.dump(args, f)

    epoch_log_file = os.path.join(folder, f"{tag}-epoch-metrics.csv")

    latest_path = os.path.join(folder, f"{tag}-latest.pt")
    save_path = os.path.join(folder, f"{tag}" + "-ep{epoch}.pt")
    best_probe_path = os.path.join(folder, f"{tag}-best-probe.pt")

    # --------------------------------------------------
    # Data
    # --------------------------------------------------
    (
        train_loader,
        ssl_val_loaders,
        probe_train_loader,
        probe_test_loader,
        class_names,
        loader_summaries,
    ) = make_crc_ssl_and_probe_loaders(
        args=args,
        method=method,
        num_workers=num_workers,
        pin_mem=pin_mem,
    )

    logger.info("DINO loader summaries:")
    logger.info(pprint.pformat(loader_summaries))

    num_classes = len(class_names)
    ipe = len(train_loader)

    # --------------------------------------------------
    # Model
    # --------------------------------------------------
    student, teacher, student_backbone, teacher_backbone = init_dino_models(
        args=args,
        device=device,
    )

    dino_loss = DINOLoss(
        out_dim=dino_cfg.get("out_dim", 65536),
        ncrops=dino_cfg.get("num_local_crops", 8) + 2,
        warmup_teacher_temp=dino_cfg.get("warmup_teacher_temp", 0.04),
        teacher_temp=dino_cfg.get("teacher_temp", 0.04),
        warmup_teacher_temp_epochs=dino_cfg.get("warmup_teacher_temp_epochs", 0),
        nepochs=num_epochs,
        student_temp=dino_cfg.get("student_temp", 0.1),
        center_momentum=dino_cfg.get("center_momentum", 0.9),
    ).to(device)

    optimizer = torch.optim.AdamW(get_params_groups(student))

    lr_schedule = cosine_scheduler(
        base_value=lr,
        final_value=final_lr,
        epochs=num_epochs,
        niter_per_ep=ipe,
        warmup_epochs=warmup,
        start_warmup_value=start_lr,
    )

    wd_schedule = cosine_scheduler(
        base_value=wd,
        final_value=final_wd,
        epochs=num_epochs,
        niter_per_ep=ipe,
    )

    momentum_schedule = cosine_scheduler(
        base_value=dino_cfg.get("momentum_teacher", 0.996),
        final_value=1.0,
        epochs=num_epochs,
        niter_per_ep=ipe,
    )

    best_probe_macro_f1 = -1.0

    def save_checkpoint(epoch, extra=None, is_best_probe=False):
        save_dict = {
            "method": "dino",
            "encoder": teacher_backbone.state_dict(),
            "student": student.state_dict(),
            "teacher": teacher.state_dict(),
            "student_backbone": student_backbone.state_dict(),
            "teacher_backbone": teacher_backbone.state_dict(),
            "dino_loss": dino_loss.state_dict(),
            "opt": optimizer.state_dict(),
            "epoch": epoch,
            "batch_size": batch_size,
            "lr": lr,
            "class_names": class_names,
            "extra": extra or {},
        }

        torch.save(save_dict, latest_path)

        if epoch % checkpoint_freq == 0:
            torch.save(save_dict, save_path.format(epoch=f"{epoch}"))

        if is_best_probe:
            torch.save(save_dict, best_probe_path)

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------
    probe_every = args.get("linear_probe", {}).get("every_n_epochs", 10)
    run_probe_at_last_epoch = args.get("linear_probe", {}).get("run_at_last_epoch", True)
    enable_linear_probe = args.get("linear_probe", {}).get("enabled", True)

    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    for epoch in range(num_epochs):
        epoch_id = epoch + 1

        student.train()
        teacher.eval()

        loss_meter = AverageMeter()
        time_meter = AverageMeter()

        pbar = tqdm(
            enumerate(train_loader),
            total=ipe,
            desc=f"DINO Epoch {epoch_id}/{num_epochs}",
            dynamic_ncols=True,
            leave=True,
        )

        for itr, images in pbar:
            global_it = epoch * ipe + itr

            images = [im.to(device, non_blocking=True) for im in images]

            def train_step():
                for i, param_group in enumerate(optimizer.param_groups):
                    param_group["lr"] = lr_schedule[global_it]
                    if i == 0:
                        param_group["weight_decay"] = wd_schedule[global_it]

                with torch.amp.autocast(
                    device_type=autocast_device,
                    dtype=torch.bfloat16,
                    enabled=use_bfloat16,
                ):
                    teacher_output = teacher(images[:2])
                    student_output = student(images)

                    loss = dino_loss(
                        student_output=student_output,
                        teacher_output=teacher_output,
                        epoch=epoch,
                        update_center=True,
                    )

                if not math.isfinite(loss.item()):
                    raise RuntimeError(f"DINO loss is not finite: {loss.item()}")

                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                clip_grad = dino_cfg.get("clip_grad", 3.0)

                if clip_grad is not None and clip_grad > 0:
                    clip_gradients(student, clip_grad)

                cancel_gradients_last_layer(
                    epoch=epoch,
                    model=student,
                    freeze_last_layer=dino_cfg.get("freeze_last_layer", 1),
                )

                optimizer.step()

                with torch.no_grad():
                    m = momentum_schedule[global_it]

                    for param_q, param_k in zip(
                        student.parameters(),
                        teacher.parameters(),
                    ):
                        param_k.data.mul_(m).add_(
                            (1.0 - m) * param_q.detach().data
                        )

                return (
                    loss.detach().item(),
                    lr_schedule[global_it],
                    wd_schedule[global_it],
                    momentum_schedule[global_it],
                )

            (loss, cur_lr, cur_wd, cur_m), etime = gpu_timer(train_step)

            loss_meter.update(loss)
            time_meter.update(etime)

            mem_mb = (
                torch.cuda.max_memory_allocated() / 1024.0**2
                if device.type == "cuda"
                else 0.0
            )

            pbar.set_postfix(
                {
                    "loss": f"{loss_meter.avg:.4f}",
                    "lr": f"{cur_lr:.2e}",
                    "wd": f"{cur_wd:.2e}",
                    "m": f"{cur_m:.4f}",
                    "mem": f"{mem_mb:.0f}MB",
                }
            )

            if itr % log_freq == 0:
                tqdm.write(
                    "[DINO ep %d | %5d/%5d] loss: %.4f [lr %.2e] [wd %.2e] [m %.4f] (%.1f ms)"
                    % (
                        epoch_id,
                        itr + 1,
                        ipe,
                        loss_meter.avg,
                        cur_lr,
                        cur_wd,
                        cur_m,
                        time_meter.avg,
                    )
                )

        train_ssl_loss = loss_meter.avg

        logger.info(f"DINO epoch {epoch_id} train_ssl_loss={train_ssl_loss:.4f}")

        # --------------------------------------------------
        # SSL validation
        # --------------------------------------------------
        pretrain_dataset = args["data"].get("pretrain_dataset", "nct_tcga").lower()

        val_ssl_loss_nct = None
        val_ssl_loss_tcga = None
        val_ssl_loss_combined = None
        nct_val_count = 0
        tcga_val_count = 0

        if pretrain_dataset in {"nct", "nct_tcga"}:
            val_ssl_loss_nct, nct_val_count = evaluate_dino_loss(
                student=student,
                teacher=teacher,
                dino_loss=dino_loss,
                loader=ssl_val_loaders["nct"],
                device=device,
                epoch=epoch,
                use_bfloat16=use_bfloat16,
            )

        if pretrain_dataset in {"tcga", "nct_tcga"}:
            val_ssl_loss_tcga, tcga_val_count = evaluate_dino_loss(
                student=student,
                teacher=teacher,
                dino_loss=dino_loss,
                loader=ssl_val_loaders["tcga"],
                device=device,
                epoch=epoch,
                use_bfloat16=use_bfloat16,
            )

        if pretrain_dataset == "nct":
            val_ssl_loss_combined = val_ssl_loss_nct

        elif pretrain_dataset == "tcga":
            val_ssl_loss_combined = val_ssl_loss_tcga

        elif pretrain_dataset == "nct_tcga":
            val_ssl_loss_combined = (
                val_ssl_loss_nct * nct_val_count
                + val_ssl_loss_tcga * tcga_val_count
            ) / max(nct_val_count + tcga_val_count, 1)

        logger.info(
            "DINO SSL validation | "
            f"NCT={val_ssl_loss_nct if val_ssl_loss_nct is not None else 'NA'} | "
            f"TCGA={val_ssl_loss_tcga if val_ssl_loss_tcga is not None else 'NA'} | "
            f"combined={val_ssl_loss_combined if val_ssl_loss_combined is not None else 'NA'}"
        )

        # --------------------------------------------------
        # Linear probe
        # --------------------------------------------------
        probe_result = {
            "probe_macro_f1": "",
            "probe_balanced_acc": "",
            "probe_macro_precision": "",
            "probe_macro_recall": "",
            "probe_acc": "",
            "probe_loss": "",
        }

        should_run_probe = False

        if enable_linear_probe:
            if probe_every > 0 and epoch_id % probe_every == 0:
                should_run_probe = True

            if run_probe_at_last_epoch and epoch_id == num_epochs:
                should_run_probe = True

        if should_run_probe:
            probe_encoder = DinoEncoderAdapter(teacher_backbone).to(device)
            probe_encoder.eval()

            probe_result = train_and_eval_linear_probe(
                encoder=probe_encoder,
                probe_train_loader=probe_train_loader,
                probe_test_loader=probe_test_loader,
                num_classes=num_classes,
                device=device,
                args=args,
                logger=logger,
                class_names=class_names,
            )

            save_linear_probe_artifacts(
                folder=folder,
                tag=tag,
                split_name=f"epoch-{epoch_id:04d}",
                result=probe_result,
                class_names=class_names,
                logger=logger,
            )

        epoch_metrics = {
            "epoch": epoch_id,
            "train_ssl_loss": train_ssl_loss,
            "val_ssl_loss_nct": val_ssl_loss_nct,
            "val_ssl_loss_tcga": val_ssl_loss_tcga,
            "val_ssl_loss_combined": val_ssl_loss_combined,
            **probe_result,
        }

        append_epoch_metrics_csv(epoch_log_file, epoch_metrics)

        is_best_probe = False

        if isinstance(probe_result.get("probe_macro_f1"), float):
            if probe_result["probe_macro_f1"] > best_probe_macro_f1:
                best_probe_macro_f1 = probe_result["probe_macro_f1"]
                is_best_probe = True

        if is_best_probe:
            save_linear_probe_artifacts(
                folder=folder,
                tag=tag,
                split_name="best",
                result=probe_result,
                class_names=class_names,
                logger=logger,
            )

        if epoch_id == num_epochs and isinstance(probe_result.get("probe_macro_f1"), float):
            save_linear_probe_artifacts(
                folder=folder,
                tag=tag,
                split_name="final",
                result=probe_result,
                class_names=class_names,
                logger=logger,
            )

        save_checkpoint(
            epoch=epoch_id,
            extra=epoch_metrics,
            is_best_probe=is_best_probe,
        )