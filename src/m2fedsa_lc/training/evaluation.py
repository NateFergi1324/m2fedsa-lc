"""Evaluation on the fused (multimodal) head."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from ..utils import to_device
from .state import load_partial_state


@torch.no_grad()
def evaluate(model, loader, task: str, split: str, device: torch.device) -> dict[str, float]:
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        batch = to_device(batch, device)
        out = model(batch["pixel_values"], batch["input_ids"], batch["attention_mask"])
        all_logits.append(out["y_hat_f"].float().cpu())
        all_labels.append(batch["label"].cpu())
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    y_true = labels.numpy()

    if task == "binary":
        preds = logits.argmax(dim=-1).numpy()
        metrics = {f"{split}_acc": float(accuracy_score(y_true, preds))}
        try:
            metrics[f"{split}_auc"] = float(roc_auc_score(y_true, F.softmax(logits, dim=-1)[:, 1].numpy()))
        except ValueError:  # only one class present
            metrics[f"{split}_auc"] = float("nan")
        return metrics

    probs = torch.sigmoid(logits).numpy()
    preds = (probs >= 0.5).astype(int)
    metrics = {f"{split}_acc": float((preds == y_true).mean())}
    try:
        metrics[f"{split}_auc"] = float(roc_auc_score(y_true, probs, average="macro"))
    except ValueError:
        metrics[f"{split}_auc"] = float("nan")
    metrics[f"{split}_f1"] = float(f1_score(y_true, preds, average="micro", zero_division=0))
    return metrics


def finalize_best(
    model, val_loader, cfg, device, best_state, best_auc, pre_stage2_auc, best_key: str, best_idx: int
) -> dict:
    """Restore the best trainable state, run the final evaluation and attach summary fields.

    ``dkts_lift`` is the best validation AUC minus the AUC at the end of stage 1.
    """
    if best_state is not None:
        load_partial_state(model, best_state)
    final = evaluate(model, val_loader, cfg.task, "final", device)
    final[best_key] = best_idx
    final["best_val_auc"] = best_auc
    final["pre_stage2_auc"] = pre_stage2_auc
    if pre_stage2_auc is not None and not math.isnan(pre_stage2_auc):
        final["dkts_lift"] = best_auc - pre_stage2_auc
    return final
