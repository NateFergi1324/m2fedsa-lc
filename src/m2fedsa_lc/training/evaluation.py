"""Evaluation on the fused (multimodal) head."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from ..utils import to_device
from .state import load_partial_state


@torch.no_grad()
def predict(model, loader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused-head logits and labels for every sample in ``loader``, in loader order."""
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        batch = to_device(batch, device)
        out = model(batch["pixel_values"], batch["input_ids"], batch["attention_mask"])
        all_logits.append(out["y_hat_f"].float().cpu())
        all_labels.append(batch["label"].cpu())
    return torch.cat(all_logits), torch.cat(all_labels)


def scores_from_logits(logits: torch.Tensor, task: str) -> np.ndarray:
    """P(hateful) per sample for ``binary``; per-label sigmoid probabilities otherwise."""
    if task == "binary":
        return F.softmax(logits, dim=-1)[:, 1].numpy()
    return torch.sigmoid(logits).numpy()


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, task: str, split: str) -> dict[str, float]:
    """AUC and accuracy, plus F1 and the predicted-positive rate for ``binary``.

    ``pos_rate`` is the fraction of samples predicted hateful. A value near 0 or 1
    means the predictions have collapsed to one class.
    """
    y_true = labels.numpy()
    scores = scores_from_logits(logits, task)

    if task == "binary":
        preds = logits.argmax(dim=-1).numpy()
        metrics = {f"{split}_acc": float(accuracy_score(y_true, preds))}
        try:
            metrics[f"{split}_auc"] = float(roc_auc_score(y_true, scores))
        except ValueError:  # only one class present
            metrics[f"{split}_auc"] = float("nan")
        metrics[f"{split}_f1"] = float(f1_score(y_true, preds, zero_division=0))
        metrics[f"{split}_pos_rate"] = float(preds.mean())
        return metrics

    preds = (scores >= 0.5).astype(int)
    metrics = {f"{split}_acc": float((preds == y_true).mean())}
    try:
        metrics[f"{split}_auc"] = float(roc_auc_score(y_true, scores, average="macro"))
    except ValueError:
        metrics[f"{split}_auc"] = float("nan")
    metrics[f"{split}_f1"] = float(f1_score(y_true, preds, average="micro", zero_division=0))
    return metrics


def evaluate(model, loader, task: str, split: str, device: torch.device) -> dict[str, float]:
    logits, labels = predict(model, loader, device)
    return compute_metrics(logits, labels, task, split)


def finalize_best(
    model, val_loader, cfg, device, best_state, best_auc, pre_stage2_auc, best_key: str, best_idx: int
) -> dict:
    """Restore the best trainable state, run the final evaluation and attach summary fields.

    ``dkts_lift`` is kept as v3 defined it: the best validation AUC over *all* epochs
    minus the AUC at the end of stage 1, so it is never negative. ``analysis`` recomputes
    the lift from the history instead (roadmap M1). ``scores`` and ``labels`` hold the
    best checkpoint's per-sample validation outputs, for confidence intervals (M5).
    """
    if best_state is not None:
        load_partial_state(model, best_state)
    logits, labels = predict(model, val_loader, device)
    final = compute_metrics(logits, labels, cfg.task, "final")
    final[best_key] = best_idx
    final["best_val_auc"] = best_auc
    final["pre_stage2_auc"] = pre_stage2_auc
    if pre_stage2_auc is not None and not math.isnan(pre_stage2_auc):
        final["dkts_lift"] = best_auc - pre_stage2_auc
    final["scores"] = scores_from_logits(logits, cfg.task).tolist()
    final["labels"] = labels.tolist()
    return final
