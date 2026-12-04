"""Command-line interface: ``m2fedsa-lc <command>`` (or ``python -m m2fedsa_lc``)."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any

from .config import Config, FederatedConfig

log = logging.getLogger("m2fedsa_lc")

DEFAULT_DATA_DIR = os.environ.get("M2FEDSA_DATA", "data/hateful_memes")
DEFAULT_OUT_DIR = os.environ.get("M2FEDSA_OUT", "results")


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help="Hateful Memes folder containing train.jsonl, dev.jsonl and img/ (env M2FEDSA_DATA; default %(default)s)",
    )
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Where results are written (default %(default)s)")
    p.add_argument("--device", default=None, help="torch device, e.g. cuda, cuda:1 or cpu (default: auto)")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a Config field, e.g. --set batch_size=32 --set lr=2e-4 (repeatable)",
    )
    p.add_argument("--limit-train", type=int, default=None, help="Use only the first N training samples")
    p.add_argument("--limit-val", type=int, default=None, help="Use only the first N validation samples")


def _setup(args, preset_overrides: dict[str, Any] | None = None):
    # Heavy imports stay inside the commands so --help is fast.
    from .data import build_datasets, build_loaders, limit
    from .utils import describe_device, get_device

    cfg = Config()
    if preset_overrides:
        cfg = cfg.replace(**preset_overrides)
    cfg = cfg.with_overrides(args.overrides)
    device = get_device(args.device)
    log.info("Device: %s", describe_device(device))

    train_ds, val_ds = build_datasets(cfg, args.data_dir)
    train_ds, val_ds = limit(train_ds, args.limit_train), limit(val_ds, args.limit_val)
    log.info("Train: %d   Val: %d   num_classes=%d", len(train_ds), len(val_ds), cfg.num_classes)
    train_loader, val_loader = build_loaders(cfg, train_ds, val_ds, pin_memory=device.type == "cuda")
    return cfg, device, train_loader, val_loader


def cmd_download_data(args) -> int:
    from .data import download_hateful_memes

    root = download_hateful_memes(args.dest)
    print(f"Data root: {root}")
    return 0


def cmd_sweep(args) -> int:
    from .experiments import ResultStore, get_preset, run_sweep

    preset = get_preset(args.preset)
    log.info("Preset %s: %s", preset.name, preset.description)
    cfg, device, train_loader, val_loader = _setup(args, preset.cfg_overrides)
    path = Path(args.results_file or Path(args.out_dir) / f"results_{preset.name}.json")
    store = ResultStore(path)
    failed = run_sweep(preset.runs, cfg, train_loader, val_loader, device, store)
    log.info("\nDone. %d experiments in %s", len(store.results), path)
    if failed:
        log.error("Failed runs: %s", ", ".join(failed))
    return 1 if failed else 0


def cmd_smoke(args) -> int:
    from .experiments import ResultStore, get_preset, run_sweep

    preset = get_preset("smoke")
    log.info("=" * 70 + "\nSMOKE TESTS: %s\n" + "=" * 70, preset.description)
    cfg, device, train_loader, val_loader = _setup(args, preset.cfg_overrides)
    store = ResultStore(None)
    failed = run_sweep(preset.runs, cfg, train_loader, val_loader, device, store)
    for r in store.results:
        log.info("   ✓ %s: best_val_auc=%.4f", r["tag"], r["final_best_val_auc"])
    for tag in failed:
        log.info("   ✗ %s FAILED", tag)
    return 1 if failed else 0


def cmd_run(args) -> int:
    from .experiments import ResultStore, RunSpec, run_sweep

    kwargs = {k: getattr(args, k) for k in ("k", "K", "bits") if getattr(args, k) is not None}
    fed = None
    if args.federated:
        fed = FederatedConfig(
            num_clients=args.num_clients,
            alpha=args.alpha,
            num_rounds=args.rounds,
            local_epochs=args.local_epochs,
            stage1_rounds=args.stage1_rounds,
            patience=args.fed_patience,
        )
    params = "".join(f"_{k}{v}" for k, v in kwargs.items())
    suffix = f"_fed_N{fed.num_clients}_a{fed.alpha}" if fed else f"_s{args.seed}"
    tag = args.tag or f"{args.kind}{params}{suffix}"
    spec = RunSpec(tag, args.kind, kwargs, args.seed, fed)

    cfg, device, train_loader, val_loader = _setup(args)
    path = Path(args.results_file or Path(args.out_dir) / "results.json")
    store = ResultStore(path)
    failed = run_sweep([spec], cfg, train_loader, val_loader, device, store)
    return 1 if failed else 0


def cmd_analyze(args) -> int:
    from .analysis import analyze

    text_tokens, dev_counts = args.text_tokens, None
    if args.data_dir:
        try:
            tokens, dev_counts = dev_split_stats(args.results, args.data_dir)
            text_tokens = text_tokens if text_tokens is not None else tokens
        except FileNotFoundError as e:
            log.warning("Skipping dev-split stats (%s); real-token bits and exact class counts are left out.", e)
    analyze(args.results, args.out_dir, text_tokens=text_tokens, dev_counts=dev_counts)
    return 0


def dev_split_stats(results_path, data_dir) -> tuple[float, tuple[int, int]]:
    """Mean real text tokens and (non-hateful, hateful) counts of the dev split the runs used."""
    from transformers import AutoTokenizer

    from .analysis import load_results
    from .data import HatefulMemesDS, find_split_files, resolve_data_root

    stored = load_results(results_path)[0].get("config", {})
    run_cfg = Config(**{k: v for k, v in stored.items() if k in Config().to_dict()})
    root = resolve_data_root(data_dir)
    _, val_jsonl = find_split_files(root)
    tokenizer = AutoTokenizer.from_pretrained(run_cfg.text_model)
    ds = HatefulMemesDS(val_jsonl, root, tokenizer, None, run_cfg.max_text_length)
    counts = ds.text_token_counts()
    labels = ds.labels
    mean_tokens = sum(counts) / max(len(counts), 1)
    dev_counts = (labels.count(0), labels.count(1))
    log.info(
        "Dev split %s: %d samples (%d non-hateful, %d hateful), %.1f real text tokens per sample (of %d)",
        val_jsonl.name,
        len(labels),
        *dev_counts,
        mean_tokens,
        run_cfg.max_text_length,
    )
    return mean_tokens, dev_counts


def build_parser() -> argparse.ArgumentParser:
    from .models.compressors import KINDS

    parser = argparse.ArgumentParser(
        prog="m2fedsa-lc",
        description="M2FedSA-LC: learned cut-layer compression for multimodal federated split learning.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download-data", help="Download Hateful Memes from Kaggle (needs kaggle credentials)")
    p.add_argument("--dest", default=DEFAULT_DATA_DIR, help="Destination folder (default %(default)s)")
    p.set_defaults(func=cmd_download_data)

    p = sub.add_parser("smoke", help="1+1 epoch run of every code path before a long sweep")
    _add_common(p)
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("sweep", help="Run a named sweep; resumes from its results file")
    _add_common(p)
    p.add_argument("--preset", default="v3", help="Sweep preset (default %(default)s)")
    p.add_argument("--results-file", default=None, help="Default: <out-dir>/results_<preset>.json")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("run", help="Train and evaluate a single configuration")
    _add_common(p)
    p.add_argument("--kind", choices=KINDS, default="none", help="Compressor at the cut layer")
    p.add_argument("--k", type=int, default=None, help="Bottleneck dim (variant_a, rlp)")
    p.add_argument("--K", type=int, default=None, help="Codebook size (variant_b)")
    p.add_argument("--bits", type=int, default=None, help="Quantisation bits (quant)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default=None, help="Run name (default derived from the options)")
    p.add_argument("--results-file", default=None, help="Default: <out-dir>/results.json")
    fed = p.add_argument_group("federated")
    fed.add_argument("--federated", action="store_true", help="Simulate federated training")
    fed.add_argument("--num-clients", type=int, default=10)
    fed.add_argument("--alpha", type=float, default=0.5, help="Dirichlet concentration (lower = more non-IID)")
    fed.add_argument("--rounds", type=int, default=18)
    fed.add_argument("--local-epochs", type=int, default=2)
    fed.add_argument("--stage1-rounds", type=int, default=8)
    fed.add_argument("--fed-patience", type=int, default=4)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("analyze", help="Summary table, rate-accuracy figure and headline findings")
    p.add_argument("results", help="Results JSON written by sweep/run")
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument(
        "--data-dir",
        default=None,
        help="Hateful Memes folder: reads the dev captions and labels for real-token uplink bits and exact "
        "class counts (needs the tokenizer, no GPU)",
    )
    p.add_argument(
        "--text-tokens",
        type=float,
        default=None,
        help="Mean real text tokens per sample, if known, instead of --data-dir",
    )
    p.set_defaults(func=cmd_analyze)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
