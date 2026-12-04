"""Hateful Memes dataset: download, discovery, Dataset and DataLoaders."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import zipfile
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

log = logging.getLogger(__name__)

KAGGLE_DATASET = "parthplc/facebook-hateful-meme-dataset"
VAL_CANDIDATES = ("dev_seen.jsonl", "dev.jsonl", "dev_unseen.jsonl")


class HatefulMemesDS(Dataset):
    """Image + caption pairs with a binary hateful label.

    Items whose image file is missing locally are dropped.
    """

    def __init__(self, jsonl_path, img_root, tokenizer, image_processor, max_len: int = 96):
        jsonl_path = Path(jsonl_path)
        self.img_root = Path(img_root)
        with open(jsonl_path) as f:
            items = [json.loads(line) for line in f if line.strip()]
        self.items = [it for it in items if (self.img_root / it["img"]).exists()]
        self.tok = tokenizer
        self.img_proc = image_processor
        self.max_len = max_len
        log.info("  %d samples usable from %s", len(self.items), jsonl_path.name)

    @property
    def labels(self) -> list[int]:
        return [int(it["label"]) for it in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def text_token_counts(self) -> list[int]:
        """Non-padding text tokens per item, exactly as ``__getitem__`` tokenizes them (no images loaded)."""
        return [int(self._tokenize(it["text"])["attention_mask"].sum()) for it in self.items]

    def _tokenize(self, text: str):
        return self.tok(text, truncation=True, padding="max_length", max_length=self.max_len, return_tensors="pt")

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(self.img_root / it["img"]).convert("RGB")
        pix = self.img_proc(img, return_tensors="pt")["pixel_values"][0]
        tok = self._tokenize(it["text"])
        return {
            "pixel_values": pix,
            "input_ids": tok["input_ids"][0],
            "attention_mask": tok["attention_mask"][0],
            "label": torch.tensor(int(it["label"]), dtype=torch.long),
        }


def resolve_data_root(path) -> Path:
    """Return the directory that actually contains ``train.jsonl`` (handles nesting)."""
    path = Path(path)
    if (path / "train.jsonl").exists():
        return path
    for p in sorted(path.rglob("train.jsonl")):
        return p.parent
    raise FileNotFoundError(f"No train.jsonl found under {path}")


def find_split_files(root: Path) -> tuple[Path, Path]:
    train = root / "train.jsonl"
    val = next((root / c for c in VAL_CANDIDATES if (root / c).exists()), None)
    if not train.exists() or val is None:
        raise FileNotFoundError(f"Missing train/dev jsonl files in {root}")
    return train, val


def download_hateful_memes(dest) -> Path:
    """Download the Kaggle mirror of Hateful Memes into ``dest`` and return the data root.

    Needs the ``kaggle`` CLI (``pip install kaggle``) and credentials in
    ``~/.kaggle/kaggle.json`` or the ``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` env vars.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "train.jsonl").exists():
        log.info("Hateful Memes already present at %s", dest)
        return resolve_data_root(dest)
    if shutil.which("kaggle") is None:
        raise RuntimeError("The kaggle CLI is not installed: pip install 'm2fedsa-lc[data]'")

    subprocess.run(
        ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(dest.parent)],
        check=True,
    )
    zip_path = dest.parent / f"{KAGGLE_DATASET.split('/')[1]}.zip"
    log.info("Extracting %s ...", zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    # The Kaggle zip nests everything under one folder: flatten it.
    entries = list(dest.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        inner = entries[0]
        for p in inner.iterdir():
            p.rename(dest / p.name)
        inner.rmdir()
    zip_path.unlink()
    root = resolve_data_root(dest)
    log.info("Extracted to %s", root)
    return root


def build_datasets(cfg, data_dir) -> tuple[HatefulMemesDS, HatefulMemesDS]:
    from transformers import AutoImageProcessor, AutoTokenizer

    root = resolve_data_root(data_dir)
    train_jsonl, val_jsonl = find_split_files(root)
    log.info("Train file: %s   Val file: %s", train_jsonl.name, val_jsonl.name)
    image_processor = AutoImageProcessor.from_pretrained(cfg.vision_model)
    tokenizer = AutoTokenizer.from_pretrained(cfg.text_model)
    train_ds = HatefulMemesDS(train_jsonl, root, tokenizer, image_processor, cfg.max_text_length)
    val_ds = HatefulMemesDS(val_jsonl, root, tokenizer, image_processor, cfg.max_text_length)
    return train_ds, val_ds


def limit(ds: Dataset, n: int | None) -> Dataset:
    """First ``n`` items of ``ds`` (keeps a ``labels`` attribute for partitioning)."""
    if not n or n >= len(ds):
        return ds
    sub = Subset(ds, list(range(n)))
    sub.labels = [ds.labels[i] for i in range(n)]
    return sub


def build_loaders(cfg, train_ds, val_ds, pin_memory: bool = True) -> tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader
