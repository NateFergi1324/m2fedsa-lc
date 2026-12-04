"""Two-stage centralized training (stage 1: decoupled CE, stage 2: full DKTS)."""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from ..config import Config
from ..losses import compute_losses
from ..utils import autocast, make_grad_scaler, to_device
from .evaluation import evaluate, finalize_best
from .schedule import get_lr
from .state import trainable_state

log = logging.getLogger(__name__)


def train_model(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    tag: str,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Train ``model`` for ``cfg.stage1_epochs + cfg.stage2_epochs`` epochs.

    Keeps the best epoch by validation AUC (early stopping only during stage 2) and
    restores it before the final evaluation. Returns ``(history, final_metrics)``.
    """
    model = model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))
    scaler = make_grad_scaler(device)

    total_epochs = cfg.stage1_epochs + cfg.stage2_epochs
    steps_per_epoch = len(train_loader)
    total_steps = total_epochs * steps_per_epoch
    warmup_steps = int(cfg.warmup_frac * total_steps)
    stage2_start_step = cfg.stage1_epochs * steps_per_epoch

    small_train_loader = None
    if cfg.eval_train_subset:
        n = min(cfg.eval_train_subset, len(train_loader.dataset))
        small_train_loader = DataLoader(
            Subset(train_loader.dataset, list(range(n))),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=0,
        )

    history: list[dict[str, Any]] = []
    best_auc, best_epoch, best_state = -1.0, 0, None
    pre_stage2_auc = None
    patience_counter = 0
    global_step = 0
    lr = cfg.lr

    for epoch in range(total_epochs):
        stage = 1 if epoch < cfg.stage1_epochs else 2
        model.train()
        t0 = time.time()
        n_batches = 0
        running: dict[str, float] = {}
        lr_min, lr_max = float("inf"), float("-inf")

        for batch in train_loader:
            lr = get_lr(
                global_step,
                total_steps,
                warmup_steps,
                cfg.lr,
                cfg.min_lr,
                stage2_start_step=stage2_start_step,
            )
            lr_min, lr_max = min(lr_min, lr), max(lr_max, lr)
            for pg in opt.param_groups:
                pg["lr"] = lr

            batch = to_device(batch, device)
            opt.zero_grad()
            with autocast(device):
                out = model(batch["pixel_values"], batch["input_ids"], batch["attention_mask"])
                loss, comps = compute_losses(out, batch["label"], cfg, stage)
            if not torch.isfinite(loss):
                opt.zero_grad()
                global_step += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            global_step += 1
            n_batches += 1
            for k, v in comps.items():
                if not math.isnan(v):
                    running[k] = running.get(k, 0.0) + v

        avg = {k: v / max(1, n_batches) for k, v in running.items()}
        val_metrics = evaluate(model, val_loader, cfg.task, "val", device)
        tr_metrics = evaluate(model, small_train_loader, cfg.task, "train", device) if small_train_loader else {}
        val_auc = val_metrics.get("val_auc", float("nan"))
        train_auc = tr_metrics.get("train_auc", float("nan"))
        log.info(
            "[%s] ep %d/%d s=%d lr_min=%.4e lr_max=%.4e steps=%d/%d loss=%.4f recon=%.4f aux=%.4f | "
            "tr_auc=%.4f val_auc=%.4f val_acc=%.4f (%.0fs)",
            tag,
            epoch + 1,
            total_epochs,
            stage,
            lr_min,
            lr_max,
            n_batches,
            global_step,
            avg.get("total", 0),
            avg.get("recon", 0),
            avg.get("aux", 0),
            train_auc,
            val_auc,
            val_metrics["val_acc"],
            time.time() - t0,
        )
        history.append({"epoch": epoch + 1, "stage": stage, "lr": lr, **avg, **val_metrics, **tr_metrics})

        if stage == 1 and epoch == cfg.stage1_epochs - 1:
            pre_stage2_auc = val_auc

        if not math.isnan(val_auc) and val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch + 1
            best_state = trainable_state(model)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience and stage == 2:
                log.info("    early stop ep %d (best ep %d auc %.4f)", epoch + 1, best_epoch, best_auc)
                break

    final = finalize_best(
        model, val_loader, cfg, device, best_state, best_auc, pre_stage2_auc, "best_epoch", best_epoch
    )
    return history, final
