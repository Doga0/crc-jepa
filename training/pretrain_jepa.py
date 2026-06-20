from models.jepa.model import init_model, init_opt, load_checkpoint
from training.logging import (
    CSVLogger,
    gpu_timer,
    grad_logger,
    AverageMeter
)
from models.jepa.utils import repeat_interleave_batch, apply_masks
from models.jepa.collator import MaskCollator
from dataset.crc_loader import make_crc_ssl_and_probe_loaders
from training.linear_probe import train_and_eval_linear_probe

import numpy as np
import torch
from torch import nn
import logging
import sys
import os
import yaml
import copy
import torch.nn.functional as F
import csv
import json
import pprint
from tqdm.auto import tqdm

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
            f"Saved linear-probe artifacts: {base_path}.json, "
            f"{base_path}-confusion-matrix.csv, "
            f"{base_path}-per-class-metrics.csv"
        )


# --------------------------------------------------
# SSL validation
# --------------------------------------------------
@torch.no_grad()
def evaluate_ssl_loss(
    encoder,
    predictor,
    target_encoder,
    loader,
    device,
    use_bfloat16: bool,
):
    encoder.eval()
    predictor.eval()
    target_encoder.eval()

    total_loss = 0.0
    total_images = 0

    autocast_device = "cuda" if device.type == "cuda" else "cpu"

    for imgs, masks_enc, masks_pred in loader:
        imgs = imgs.to(device, non_blocking=True)

        masks_enc = [
            m.to(device, non_blocking=True) for m in masks_enc
        ]

        masks_pred = [
            m.to(device, non_blocking=True) for m in masks_pred
        ]

        with torch.amp.autocast(
            device_type=autocast_device,
            dtype=torch.bfloat16,
            enabled=use_bfloat16,
        ):
            h = target_encoder(imgs)
            h = F.layer_norm(h, (h.size(-1),))

            B = len(h)

            h = apply_masks(h, masks_pred)
            h = repeat_interleave_batch(h, B, repeat=len(masks_enc))

            z = encoder(imgs, masks_enc)
            z = predictor(z, masks_enc, masks_pred)

            loss = F.smooth_l1_loss(z, h)

        bs = imgs.size(0)

        total_loss += float(loss.item()) * bs
        total_images += bs

    avg_loss = total_loss / max(total_images, 1)

    return avg_loss, total_images

def pretrain(args, resume_preempt=False):
    
    use_bfloat16 = args['meta']['use_bfloat16']
    model_name = args['meta']['model_name']
    load_model = args['meta']['load_checkpoint'] or resume_preempt
    r_file = args['meta']['read_checkpoint']
    pred_depth = args['meta']['pred_depth']
    pred_emb_dim = args['meta']['pred_emb_dim']

    if not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)

    # --------------------------------------------------
    # Data config
    # --------------------------------------------------
    batch_size = args["data"]["batch_size"]
    pin_mem = args["data"]["pin_mem"]
    num_workers = args["data"]["num_workers"]
    crop_size = args["data"]["crop_size"]

    # --------------------------------------------------
    # Mask config
    # --------------------------------------------------
    allow_overlap = args["mask"]["allow_overlap"]
    patch_size = args["mask"]["patch_size"]
    num_enc_masks = args["mask"]["num_enc_masks"]
    min_keep = args["mask"]["min_keep"]
    enc_mask_scale = args["mask"]["enc_mask_scale"]
    num_pred_masks = args["mask"]["num_pred_masks"]
    pred_mask_scale = args["mask"]["pred_mask_scale"]
    aspect_ratio = args["mask"]["aspect_ratio"]

    # --------------------------------------------------
    # Optimization config
    # --------------------------------------------------
    ema = args["optimization"]["ema"]
    ipe_scale = args["optimization"]["ipe_scale"]
    wd = float(args["optimization"]["weight_decay"])
    final_wd = float(args["optimization"]["final_weight_decay"])
    num_epochs = args["optimization"]["epochs"]
    warmup = args["optimization"]["warmup"]
    start_lr = args["optimization"]["start_lr"]
    lr = args["optimization"]["lr"]
    final_lr = args["optimization"]["final_lr"]

    # --------------------------------------------------
    # Logging paths
    # --------------------------------------------------
    folder = args["logging"]["folder"]
    tag = args["logging"]["write_tag"]

    dump = os.path.join(folder, 'params-ijepa.yaml')
    with open(dump, 'w') as f:
        yaml.dump(args, f)

    # -- log/checkpointing paths
    log_file = os.path.join(folder, f"{tag}.csv")
    epoch_log_file = os.path.join(folder, f"{tag}-epoch-metrics.csv")

    save_path = os.path.join(folder, f"{tag}" + "-ep{epoch}.pt")
    latest_path = os.path.join(folder, f"{tag}-latest.pt")
    best_probe_path = os.path.join(folder, f"{tag}-best-probe.pt")

    load_path = None
    if load_model:
        load_path = os.path.join(folder, r_file) if r_file is not None else latest_path

    csv_logger = CSVLogger(log_file,
                           ('%d', 'epoch'),
                           ('%d', 'itr'),
                           ('%.5f', 'loss'),
                           ('%.5f', 'mask-A'),
                           ('%.5f', 'mask-B'),
                           ('%d', 'time (ms)'))

    # -- init model
    encoder, predictor = init_model(
        device=device,
        patch_size=patch_size,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_emb_dim=pred_emb_dim,
        model_name=model_name)
    target_encoder = copy.deepcopy(encoder)

    for p in target_encoder.parameters():
        p.requires_grad = False

    mask_collator = MaskCollator(
        input_size=crop_size,
        patch_size=patch_size,
        pred_mask_scale=pred_mask_scale,
        enc_mask_scale=enc_mask_scale,
        aspect_ratio=aspect_ratio,
        nenc=num_enc_masks,
        npred=num_pred_masks,
        allow_overlap=allow_overlap,
        min_keep=min_keep)

    # --------------------------------------------------
    # Loaders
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
        collator=mask_collator,
        num_workers=num_workers,
        pin_mem=pin_mem,
    )
    logger.info("Loader summaries:")
    logger.info(pprint.pformat(loader_summaries))

    num_classes = len(class_names)

    ipe = len(train_loader)

    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        encoder=encoder,
        predictor=predictor,
        wd=wd,
        final_wd=final_wd,
        start_lr=start_lr,
        ref_lr=lr,
        final_lr=final_lr,
        iterations_per_epoch=ipe,
        warmup=warmup,
        num_epochs=num_epochs,
        ipe_scale=ipe_scale,
        use_bfloat16=use_bfloat16
    )

    # -- momentum schedule
    momentum_scheduler = (ema[0] + i*(ema[1]-ema[0])/(ipe*num_epochs*ipe_scale)
                          for i in range(int(ipe*num_epochs*ipe_scale)+1))
    
    start_epoch = 0
    # -- load training checkpoint
    if load_model:
        encoder, predictor, target_encoder, optimizer, scaler, start_epoch = load_checkpoint(
            device=device,
            r_path=load_path,
            encoder=encoder,
            predictor=predictor,
            target_encoder=target_encoder,
            opt=optimizer,
            scaler=scaler)
        for _ in range(start_epoch*ipe):
            scheduler.step()
            wd_scheduler.step()
            next(momentum_scheduler)
            mask_collator.step()

    best_probe_macro_f1 = -1.0

    def save_checkpoint(epoch, extra: dict | None = None, is_best_probe: bool = False):
        save_dict = {
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "target_encoder": target_encoder.state_dict(),
            "opt": optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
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

    for epoch in range(start_epoch, num_epochs):
        epoch_id = epoch + 1

        logger.info(f"Epoch {epoch_id}")

        encoder.train()
        predictor.train()
        target_encoder.eval() 

        loss_meter = AverageMeter()
        maskA_meter = AverageMeter()
        maskB_meter = AverageMeter()
        time_meter = AverageMeter()

        pbar = tqdm(
            enumerate(train_loader),
            total=ipe,
            desc=f"Epoch {epoch_id}/{num_epochs}",
            dynamic_ncols=True,
            leave=True,
        )

        for itr, (imgs, masks_enc, masks_pred) in pbar:

            def load_imgs():
                imgs_cuda = imgs.to(device, non_blocking=True)

                masks_enc_cuda = [
                    m.to(device, non_blocking=True) for m in masks_enc
                ]
                masks_pred_cuda = [
                    m.to(device, non_blocking=True) for m in masks_pred
                ]

                return imgs_cuda, masks_enc_cuda, masks_pred_cuda
            imgs, masks_enc, masks_pred = load_imgs()
            maskA_meter.update(len(masks_enc[0]))
            maskB_meter.update(len(masks_pred[0]))

            def train_step():
                _new_lr = scheduler.step()
                _new_wd = wd_scheduler.step()
                # --

                def forward_target():
                    with torch.no_grad():
                        h = target_encoder(imgs)
                        h = F.layer_norm(h, (h.size(-1),))  # normalize over feature-dim
                        B = len(h)
                        # -- create targets (masked regions of h)
                        h = apply_masks(h, masks_pred)
                        h = repeat_interleave_batch(h, B, repeat=len(masks_enc))
                        return h

                def forward_context():
                    z = encoder(imgs, masks_enc)
                    z = predictor(z, masks_enc, masks_pred)
                    return z

                def loss_fn(z, h):
                    loss = F.smooth_l1_loss(z, h)
                    return loss
                
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bfloat16):
                    h = forward_target()
                    z = forward_context()
                    loss = loss_fn(z, h)

                #  Step 2. Backward & step
                if use_bfloat16:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                grad_stats = grad_logger(encoder.named_parameters())
                optimizer.zero_grad()

                with torch.no_grad():
                    m = next(momentum_scheduler)
                    for param_q, param_k in zip(encoder.parameters(), target_encoder.parameters()):
                        param_k.data.mul_(m).add_((1.-m) * param_q.detach().data)

                return (loss.detach().item(), _new_lr, _new_wd, grad_stats)
            (loss, _new_lr, _new_wd, grad_stats), etime = gpu_timer(train_step)
            loss_meter.update(loss)
            time_meter.update(etime)

            if device.type == "cuda":
                mem_mb = torch.cuda.max_memory_allocated() / 1024.0**2
            else:
                mem_mb = 0.0

            pbar.set_postfix({
                "loss": f"{loss_meter.avg:.4f}",
                "lr": f"{_new_lr:.2e}",
                "wd": f"{_new_wd:.2e}",
                "maskA": f"{maskA_meter.avg:.1f}",
                "maskB": f"{maskB_meter.avg:.1f}",
                "mem": f"{mem_mb:.0f}MB",
            })

            def log_stats():
                epoch_progress = 100.0 * (itr + 1) / ipe

                global_step = epoch * ipe + itr + 1
                total_steps = num_epochs * ipe
                global_progress = 100.0 * global_step / total_steps

                csv_logger.log(epoch + 1, itr, loss, maskA_meter.val, maskB_meter.val, etime)
                if (itr % log_freq == 0) or np.isnan(loss) or np.isinf(loss):
                    tqdm.write(
                        '[ep %d | %6.2f%% | total %6.2f%% | %5d/%5d] loss: %.3f '
                        'masks: %.1f %.1f '
                        '[wd: %.2e] [lr: %.2e] '
                        '[mem: %.2f MB] '
                        '(%.1f ms)'
                        % (
                            epoch + 1,
                            epoch_progress,
                            global_progress,
                            itr + 1,
                            ipe,
                            loss_meter.avg,
                            maskA_meter.avg,
                            maskB_meter.avg,
                            _new_wd,
                            _new_lr,
                            mem_mb,
                            time_meter.avg,
                        )
                    )
                    
                    if grad_stats is not None:
                        tqdm.write(
                            '[ep %d | %6.2f%% | total %6.2f%% | %5d/%5d] '
                            'grad_stats: [%.2e %.2e] (%.2e, %.2e)'
                            % (
                                epoch + 1,
                                epoch_progress,
                                global_progress,
                                itr + 1,
                                ipe,
                                grad_stats.first_layer,
                                grad_stats.last_layer,
                                grad_stats.min,
                                grad_stats.max,
                            )
                        )
                                    
            log_stats()

            assert not np.isnan(loss), 'loss is nan'

        train_ssl_loss = loss_meter.avg

        logger.info(f"Epoch {epoch_id} train_ssl_loss={train_ssl_loss:.4f}")

        # --------------------------------------------------
        # SSL validation
        # --------------------------------------------------
        pretrain_dataset = args["data"].get("pretrain_dataset", "nct_tcga").lower()

        val_ssl_loss_nct = None
        val_ssl_loss_tcga = None
        val_ssl_loss_combined = None

        nct_val_count = 0
        tcga_val_count = 0


        def fmt_loss(x):
            return "NA" if x is None else f"{x:.4f}"

        if pretrain_dataset == "nct":
            val_ssl_loss_nct, nct_val_count = evaluate_ssl_loss(
                encoder=encoder,
                predictor=predictor,
                target_encoder=target_encoder,
                loader=ssl_val_loaders["nct"],
                device=device,
                use_bfloat16=use_bfloat16,
            )

            val_ssl_loss_combined = val_ssl_loss_nct

            logger.info(
                f"SSL validation | "
                f"NCT={fmt_loss(val_ssl_loss_nct)}"
            )

        elif pretrain_dataset == "tcga":
            val_ssl_loss_tcga, tcga_val_count = evaluate_ssl_loss(
                encoder=encoder,
                predictor=predictor,
                target_encoder=target_encoder,
                loader=ssl_val_loaders["tcga"],
                device=device,
                use_bfloat16=use_bfloat16,
            )

            val_ssl_loss_combined = val_ssl_loss_tcga

            logger.info(
                f"SSL validation | "
                f"TCGA={fmt_loss(val_ssl_loss_tcga)}"
            )

        elif pretrain_dataset == "nct_tcga":
            val_ssl_loss_nct, nct_val_count = evaluate_ssl_loss(
                encoder=encoder,
                predictor=predictor,
                target_encoder=target_encoder,
                loader=ssl_val_loaders["nct"],
                device=device,
                use_bfloat16=use_bfloat16,
            )

            val_ssl_loss_tcga, tcga_val_count = evaluate_ssl_loss(
                encoder=encoder,
                predictor=predictor,
                target_encoder=target_encoder,
                loader=ssl_val_loaders["tcga"],
                device=device,
                use_bfloat16=use_bfloat16,
            )

            val_ssl_loss_combined = (
                val_ssl_loss_nct * nct_val_count
                + val_ssl_loss_tcga * tcga_val_count
            ) / max(nct_val_count + tcga_val_count, 1)

            logger.info(
                f"SSL validation | "
                f"NCT={fmt_loss(val_ssl_loss_nct)} | "
                f"TCGA={fmt_loss(val_ssl_loss_tcga)} | "
                f"combined={fmt_loss(val_ssl_loss_combined)}"
            )

        else:
            raise ValueError(f"Unknown pretrain_dataset: {pretrain_dataset}")

        # --------------------------------------------------
        # Periodic linear probe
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
            probe_result = train_and_eval_linear_probe(
                encoder=encoder,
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

        # --------------------------------------------------
        # Epoch metrics CSV
        # --------------------------------------------------
        epoch_metrics = {
            "epoch": epoch_id,
            "train_ssl_loss": train_ssl_loss,
            **probe_result,
        }

        if pretrain_dataset == "nct":
            epoch_metrics.update({
                "val_ssl_loss_nct": val_ssl_loss_nct,
            })

        elif pretrain_dataset == "tcga":
            epoch_metrics.update({
                "val_ssl_loss_tcga": val_ssl_loss_tcga,
            })

        elif pretrain_dataset == "nct_tcga":
            epoch_metrics.update({
                "val_ssl_loss_nct": val_ssl_loss_nct,
                "val_ssl_loss_tcga": val_ssl_loss_tcga,
                "val_ssl_loss_combined": val_ssl_loss_combined,
            })

        else:
            raise ValueError(f"Unknown pretrain_dataset: {pretrain_dataset}")

        append_epoch_metrics_csv(epoch_log_file, epoch_metrics)

        # --------------------------------------------------
        # Save checkpoint
        # --------------------------------------------------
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
