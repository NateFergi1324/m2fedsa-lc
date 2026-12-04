"""Experiment configuration.

Defaults reproduce the settings used for the v3 results in
``notebooks/M2FedSA_LC_Implementation.ipynb``. In the notebook several of these
values (learning rate, weight decay, epoch counts, patience) were hard-coded in
the training loop rather than read from ``Config``; here they are wired through
so a single object describes a run.
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class Config:
    # ---- Backbones (matching the M2FedSA paper for Hateful Memes: Swin 2D + RoBERTa) ----
    vision_model: str = "microsoft/swin-tiny-patch4-window7-224"
    text_model: str = "roberta-base"

    # ---- U-shape split fractions ----
    # Fraction of vision/text transformer layers that live on the CLIENT (low-level
    # encoder); the remaining layers live on S_main (high-level encoder).
    vision_client_frac: float = 0.5  # Swin-T has 4 stages -> first 2 on the client
    text_client_frac: float = 0.5  # RoBERTa-base has 12 layers -> 6 on the client

    # ---- Adapters / fusion ----
    adapter_dim: int = 64  # matches the ICML paper
    fusion_dim: int = 256

    # ---- Task ----
    task: str = "binary"  # "binary" (Hateful Memes) or "multilabel" (e.g. MM-IMDB)
    num_classes: int = 2
    max_text_length: int = 96

    # ---- Data loading ----
    batch_size: int = 16
    num_workers: int = 2

    # ---- Centralized training ----
    stage1_epochs: int = 6  # decoupled CE (+ recon + rate for LC variants)
    stage2_epochs: int = 10  # full joint objective with DKTS
    patience: int = 5  # early-stopping patience (only applied in stage 2)
    lr: float = 1e-4
    min_lr: float = 1e-6
    warmup_frac: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_train_subset: int = 500  # samples of train set re-evaluated each epoch (0 = off)

    # ---- DKTS loss weights (from the M2FedSA paper) ----
    lambda_0: float = 0.6  # CE term
    lambda_1: float = 0.2  # feature-level transfer
    lambda_2: float = 0.2  # decision-level transfer

    # ---- Compression loss weights ----
    lambda_3: float = 0.1  # reconstruction penalty weight
    beta: float = 1e-4  # rate regularizer weight

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def replace(self, **overrides: Any) -> Config:
        return dataclasses.replace(self, **overrides)

    def with_overrides(self, pairs: list[str]) -> Config:
        """Apply ``key=value`` strings (as given on the command line)."""
        types = {f.name: f.type for f in dataclasses.fields(self)}
        updates: dict[str, Any] = {}
        for pair in pairs:
            if "=" not in pair:
                raise ValueError(f"Override must look like key=value, got {pair!r}")
            key, raw = pair.split("=", 1)
            key = key.strip()
            if key not in types:
                raise KeyError(f"Unknown config field {key!r}")
            current = getattr(self, key)
            updates[key] = _coerce(raw.strip(), type(current))
        return self.replace(**updates)


@dataclass
class FederatedConfig:
    """Multi-client simulation with a Dirichlet(alpha) label partition."""

    num_clients: int = 10
    alpha: float = 0.5  # Dirichlet concentration; lower = more non-IID
    num_rounds: int = 18
    local_epochs: int = 2
    stage1_rounds: int | None = 8  # None -> num_rounds // 2
    patience: int = 4

    @property
    def mode(self) -> str:
        return f"federated_N{self.num_clients}_a{self.alpha}"

    @property
    def resolved_stage1_rounds(self) -> int:
        return self.stage1_rounds if self.stage1_rounds is not None else self.num_rounds // 2


def _coerce(raw: str, kind: type) -> Any:
    if kind is bool:
        return raw.lower() in {"1", "true", "yes", "y"}
    if kind in (int, float, str):
        return kind(raw)
    return raw
