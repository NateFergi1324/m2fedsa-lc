"""Federated simulation: Dirichlet non-IID partitioning and modality-aware FedAvg."""

from __future__ import annotations

import logging
import math
import time
from collections import Counter
from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..config import Config, FederatedConfig
from ..losses import compute_losses
from ..utils import autocast, make_grad_scaler, to_device
from .evaluation import evaluate, finalize_best
from .state import trainable_keys, trainable_state

log = logging.getLogger(__name__)


def dirichlet_partition(labels, num_clients: int, alpha: float, seed: int = 42) -> list[np.ndarray]:
    """Split sample indices across clients with Dirichlet(alpha) class proportions.

    Lower ``alpha`` means more non-IID. Every client gets at least one sample.
    """
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    n_classes = int(labels.max()) + 1
    client_idx: list[list[int]] = [[] for _ in range(num_clients)]
    for c in range(n_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet([alpha] * num_clients)
        proportions = np.clip(proportions, 1e-3, None)
        proportions = proportions / proportions.sum()
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        for i, chunk in enumerate(np.split(idx_c, splits)):
            client_idx[i].extend(chunk.tolist())
    for i, idxs in enumerate(client_idx):
        if not idxs:
            donor = max(range(num_clients), key=lambda j: len(client_idx[j]))
            client_idx[i].append(client_idx[donor].pop())
    for i in range(num_clients):
        rng.shuffle(client_idx[i])
    return [np.array(c, dtype=int) for c in client_idx]


def make_client_loaders(
    train_ds, partitions: Sequence[np.ndarray], batch_size: int, num_workers: int = 2, pin_memory: bool = True
) -> list[DataLoader]:
    return [
        DataLoader(
            Subset(train_ds, idxs.tolist()),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        for idxs in partitions
    ]


def modality_group(name: str) -> str:
    """'vision', 'text' or 'global' aggregation group for a state-dict key.

    Follows M2FedSA's rules: MA adapters, per-modality heads and compressors are
    averaged within their modality; TA adapters, fusion, projections and the
    multimodal head are averaged over all clients.
    """
    if name.startswith(("vision.ma", "v_compressor", "classifier_v")):
        return "vision"
    if name.startswith(("text.ma", "t_compressor", "classifier_t")):
        return "text"
    return "global"


def fedavg_modality_aware(
    global_state: dict[str, torch.Tensor],
    client_partials: list[dict[str, torch.Tensor]],
    client_sizes: list[int],
    client_modalities: list[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Sample-weighted average of client partial state dicts, per modality group.

    ``client_modalities`` holds 'vision', 'text' or 'both' per client (default:
    all 'both', i.e. plain FedAvg). Integer tensors are copied, not averaged.
    """
    if client_modalities is None:
        client_modalities = ["both"] * len(client_partials)
    eligible = {
        "global": list(range(len(client_partials))),
        "vision": [i for i, m in enumerate(client_modalities) if m in ("vision", "both")],
        "text": [i for i, m in enumerate(client_modalities) if m in ("text", "both")],
    }

    new_state = {k: v.clone() for k, v in global_state.items()}
    for k in client_partials[0]:
        participants = eligible[modality_group(k)]
        if not participants:
            continue
        ref = client_partials[participants[0]][k]
        if not torch.is_tensor(ref):
            new_state[k] = ref
            continue
        if not ref.is_floating_point():
            new_state[k] = ref.clone()
            continue
        total = sum(client_sizes[i] for i in participants)
        stacked = torch.stack([client_partials[i][k].float() * (client_sizes[i] / total) for i in participants])
        new_state[k] = stacked.sum(dim=0).to(ref.dtype)
    return new_state


def _local_train(local, loader, cfg: Config, stage: int, local_epochs: int, device) -> None:
    trainable = [p for p in local.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = make_grad_scaler(device)
    local.train()
    for _ in range(local_epochs):
        for batch in loader:
            batch = to_device(batch, device)
            opt.zero_grad()
            with autocast(device):
                out = local(batch["pixel_values"], batch["input_ids"], batch["attention_mask"])
                loss, _ = compute_losses(out, batch["label"], cfg, stage)
            if not torch.isfinite(loss):
                opt.zero_grad()
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
            scaler.step(opt)
            scaler.update()


def federated_train(
    global_model,
    client_loaders: list[DataLoader],
    val_loader: DataLoader,
    cfg: Config,
    fed: FederatedConfig,
    tag: str,
    device: torch.device,
    client_modalities: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run ``fed.num_rounds`` rounds of local training + modality-aware FedAvg.

    Only the trainable slice (~2-3M values) is collected from clients and averaged,
    never the frozen backbone weights.
    """
    global_model = global_model.to(device)
    keep_keys = trainable_keys(global_model)
    client_sizes = [len(loader.dataset) for loader in client_loaders]
    if client_modalities is None:
        client_modalities = ["both"] * len(client_loaders)
    stage1_rounds = fed.resolved_stage1_rounds
    log.info("  Federated: %d clients, sizes=%s, total=%d", len(client_loaders), client_sizes, sum(client_sizes))
    log.info("  Aggregating %d trainable parameters/buffers per round", len(keep_keys))
    log.info("  Modality-aware aggregation: %s", dict(Counter(client_modalities)))

    history: list[dict[str, Any]] = []
    best_auc, best_round, best_partial = -1.0, 0, None
    pre_stage2_auc = None
    patience_counter = 0

    for rnd in range(fed.num_rounds):
        stage = 1 if rnd < stage1_rounds else 2
        t0 = time.time()
        client_partials = []
        for loader in client_loaders:
            local = deepcopy(global_model).to(device)
            _local_train(local, loader, cfg, stage, fed.local_epochs, device)
            client_partials.append(trainable_state(local, keep_keys))
            del local
            if device.type == "cuda":
                torch.cuda.empty_cache()

        new_state = fedavg_modality_aware(global_model.state_dict(), client_partials, client_sizes, client_modalities)
        global_model.load_state_dict(new_state, strict=False)

        val_metrics = evaluate(global_model, val_loader, cfg.task, "val", device)
        val_auc = val_metrics.get("val_auc", float("nan"))
        log.info(
            "[%s] round %d/%d stage=%d | val_auc=%.4f val_acc=%.4f (%.0fs)",
            tag,
            rnd + 1,
            fed.num_rounds,
            stage,
            val_auc,
            val_metrics["val_acc"],
            time.time() - t0,
        )
        history.append({"round": rnd + 1, "stage": stage, **val_metrics})

        if stage == 1 and rnd == stage1_rounds - 1:
            pre_stage2_auc = val_auc

        if not math.isnan(val_auc) and val_auc > best_auc:
            best_auc, best_round = val_auc, rnd + 1
            best_partial = trainable_state(global_model, keep_keys)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= fed.patience and stage == 2:
                log.info("    early stop round %d (best round %d auc %.4f)", rnd + 1, best_round, best_auc)
                break

    final = finalize_best(
        global_model, val_loader, cfg, device, best_partial, best_auc, pre_stage2_auc, "best_round", best_round
    )
    return history, final
