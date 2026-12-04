"""Learning-rate schedule: linear warmup, then a cosine decay restarted at stage 2."""

from __future__ import annotations

import math


def get_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr: float = 1e-6,
    stage2_start_step: int | None = None,
) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    if stage2_start_step is not None and step >= stage2_start_step:
        s2_total = total_steps - stage2_start_step
        progress = (step - stage2_start_step) / max(1, s2_total)
    else:
        s1_total = (stage2_start_step or total_steps) - warmup_steps
        progress = (step - warmup_steps) / max(1, s1_total)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))
