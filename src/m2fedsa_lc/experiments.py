"""Experiment runner, sweep presets and a resumable results store."""

from __future__ import annotations

import gc
import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from .bitrate import bits_per_sample, mean_text_tokens, real_token_bits
from .config import Config, FederatedConfig
from .models import M2FedSA_LC, build_compressor_pair
from .training import dirichlet_partition, federated_train, make_client_loaders, train_model
from .utils import set_seed

log = logging.getLogger(__name__)


@dataclass
class RunSpec:
    """One training run: a compressor choice, a seed, and centralized or federated mode."""

    tag: str
    kind: str
    kwargs: dict[str, Any] = field(default_factory=dict)
    seed: int = 42
    federated: FederatedConfig | None = None

    @property
    def mode(self) -> str:
        return "centralized" if self.federated is None else self.federated.mode

    @property
    def key(self) -> tuple[str, int, str]:
        return (self.tag, self.seed, self.mode)


@dataclass
class Preset:
    name: str
    runs: list[RunSpec]
    cfg_overrides: dict[str, Any] = field(default_factory=dict)
    description: str = ""


# ─── v3 sweep: the configuration behind the reported results ────────────────
# Best-of-each-family from the v2 results: B1 (ceiling), Quant-8 (task-agnostic
# baseline), Variant A k=64 (rate matched to Quant-8), Variant B K=128 (extreme).
V3_METHODS: list[tuple[str, str, dict[str, Any]]] = [
    ("B1_no_compression", "none", {}),
    ("B2_quant8", "quant", {"bits": 8}),
    ("VariantA_k64", "variant_a", {"k": 64}),
    ("VariantB_K128", "variant_b", {"K": 128}),
]
V3_CENTRALIZED_SEEDS = (42, 123, 7)
V3_FED_CLIENTS = 10
V3_FED_ALPHAS = (0.5, 1.0, 0.1)


def _v3_fed(alpha: float) -> FederatedConfig:
    return FederatedConfig(
        num_clients=V3_FED_CLIENTS, alpha=alpha, num_rounds=18, local_epochs=2, stage1_rounds=8, patience=4
    )


def v3_runs() -> list[RunSpec]:
    runs = [RunSpec(f"{tag}_s{seed}", kind, kw, seed) for tag, kind, kw in V3_METHODS for seed in V3_CENTRALIZED_SEEDS]
    # Same order as the notebook: alpha in {0.5, 1.0} first, then the alpha=0.1 runs.
    for alphas in (V3_FED_ALPHAS[:2], V3_FED_ALPHAS[2:]):
        runs += [
            RunSpec(f"{tag}_fed_N{V3_FED_CLIENTS}_a{a}", kind, kw, 42, _v3_fed(a))
            for tag, kind, kw in V3_METHODS
            for a in alphas
        ]
    return runs


def smoke_runs() -> list[RunSpec]:
    return [
        RunSpec("smoke_B1", "none", {}),
        RunSpec("smoke_VarA", "variant_a", {"k": 64}),
        RunSpec("smoke_VarB", "variant_b", {"K": 128}),
        RunSpec(
            "smoke_FED",
            "none",
            {},
            federated=FederatedConfig(
                num_clients=3, alpha=1.0, num_rounds=2, local_epochs=1, stage1_rounds=1, patience=99
            ),
        ),
    ]


PRESETS: dict[str, Callable[[], Preset]] = {
    "v3": lambda: Preset(
        "v3",
        v3_runs(),
        description="4 methods x 3 seeds centralized + 4 methods x alpha {0.5, 1.0, 0.1} federated (24 runs)",
    ),
    "smoke": lambda: Preset(
        "smoke",
        smoke_runs(),
        cfg_overrides={"stage1_epochs": 1, "stage2_epochs": 1, "patience": 99, "eval_train_subset": 0},
        description="1+1 epoch check of every code path (B1, Variant A, Variant B, federated)",
    ),
}


def get_preset(name: str) -> Preset:
    try:
        return PRESETS[name]()
    except KeyError:
        raise KeyError(f"Unknown preset {name!r}; choose from {sorted(PRESETS)}") from None


# ─── Single run ─────────────────────────────────────────────────────────────


def build_model(cfg: Config, kind: str, **kw) -> M2FedSA_LC:
    v_fn, t_fn = build_compressor_pair(kind, **kw)
    return M2FedSA_LC(cfg, v_fn, t_fn, num_classes=cfg.num_classes)


ModelBuilder = Callable[..., torch.nn.Module]


def run_experiment(
    spec: RunSpec,
    cfg: Config,
    train_loader,
    val_loader,
    device: torch.device,
    model_builder: ModelBuilder = build_model,
) -> dict[str, Any]:
    """Build, train and evaluate one model; return a JSON-serialisable result dict."""
    log.info("\n━━━ RUNNING: %s (seed=%d) ━━━", spec.tag, spec.seed)
    set_seed(spec.seed)
    model = model_builder(cfg, spec.kind, **spec.kwargs).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    v_bits, t_bits = bits_per_sample(model, val_loader, device)
    log.info(
        "  Trainable=%s  Uplink bits/sample: v=%s t=%s total=%s",
        f"{n_trainable:,}",
        f"{v_bits:,.0f}",
        f"{t_bits:,.0f}",
        f"{v_bits + t_bits:,.0f}",
    )

    if spec.federated is None:
        hist, final = train_model(model, train_loader, val_loader, cfg, spec.tag, device)
    else:
        fed = spec.federated
        dataset = train_loader.dataset
        partitions = dirichlet_partition(dataset.labels, fed.num_clients, fed.alpha, seed=spec.seed)
        client_loaders = make_client_loaders(
            dataset, partitions, cfg.batch_size, num_workers=cfg.num_workers, pin_memory=device.type == "cuda"
        )
        hist, final = federated_train(model, client_loaders, val_loader, cfg, fed, spec.tag, device)

    # Measured after training: iterating a DataLoader draws from the global RNG, so doing
    # this earlier would change the shuffle order and break parity with v3.
    text_positions = int(next(iter(val_loader))["attention_mask"].shape[1])
    text_tokens = mean_text_tokens(val_loader)

    result: dict[str, Any] = {
        "tag": spec.tag,
        "kind": spec.kind,
        "kwargs": spec.kwargs,
        "seed": spec.seed,
        "mode": spec.mode,
        "uplink_bits_vision": v_bits,
        "uplink_bits_text": t_bits,
        "uplink_bits_total": v_bits + t_bits,
        "text_positions": text_positions,
        "val_mean_text_tokens": text_tokens,
        "uplink_bits_text_real": real_token_bits(t_bits, text_positions, text_tokens),
        "trainable_params": n_trainable,
        **{f"final_{k}": v for k, v in final.items()},
        "history": hist,
        "config": cfg.to_dict(),
    }
    if spec.federated is not None:
        result["federated_config"] = asdict(spec.federated)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


# ─── Results store with resume ──────────────────────────────────────────────


class ResultStore:
    """List of result dicts persisted to JSON (plus a summary CSV) after every run.

    Re-opening the same file resumes a sweep: runs whose ``(tag, seed, mode)`` key is
    already present are skipped. ``path=None`` keeps results in memory only.
    """

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self.results: list[dict[str, Any]] = []
        if self.path and self.path.exists():
            with open(self.path) as f:
                self.results = json.load(f)
            log.info("Resuming: %d experiments already in %s", len(self.results), self.path)

    @property
    def done(self) -> set[tuple[str, int, str]]:
        return {(r["tag"], r["seed"], r["mode"]) for r in self.results}

    @property
    def summary_path(self) -> Path | None:
        return self.path.with_name(f"{self.path.stem}_summary.csv") if self.path else None

    def add(self, result: dict[str, Any]) -> None:
        self.results.append(result)
        self.save()

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        rows = [
            {
                "tag": r["tag"],
                "kind": r["kind"],
                "seed": r["seed"],
                "mode": r["mode"],
                "uplink_kbits": r["uplink_bits_total"] / 1000,
                "best_val_auc": r.get("final_best_val_auc", float("nan")),
                "best_epoch_or_round": r.get("final_best_epoch", r.get("final_best_round", -1)),
                "dkts_lift": r.get("final_dkts_lift", float("nan")),
            }
            for r in self.results
        ]
        pd.DataFrame(rows).to_csv(self.summary_path, index=False)


def run_sweep(
    runs: list[RunSpec],
    cfg: Config,
    train_loader,
    val_loader,
    device: torch.device,
    store: ResultStore,
    model_builder: ModelBuilder = build_model,
) -> list[str]:
    """Run every spec not already in ``store``. Returns the tags that failed."""
    failed = []
    done = store.done
    for spec in runs:
        if spec.key in done:
            log.info("skip %s (already done)", spec.tag)
            continue
        try:
            store.add(run_experiment(spec, cfg, train_loader, val_loader, device, model_builder))
        except Exception:
            log.exception("FAILED %s", spec.tag)
            failed.append(spec.tag)
    return failed
