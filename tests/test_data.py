import json

import pytest
import torch
from PIL import Image

from m2fedsa_lc.config import Config
from m2fedsa_lc.data import HatefulMemesDS, find_split_files, limit, resolve_data_root


class FakeTokenizer:
    def __call__(self, text, truncation, padding, max_length, return_tensors):
        ids = torch.zeros(1, max_length, dtype=torch.long)
        ids[0, : min(len(text), max_length)] = 5
        return {"input_ids": ids, "attention_mask": (ids > 0).long()}


class FakeImageProcessor:
    def __call__(self, img, return_tensors):
        return {"pixel_values": torch.zeros(1, 3, 8, 8)}


@pytest.fixture
def memes_dir(tmp_path):
    root = tmp_path / "outer" / "hateful_memes"
    (root / "img").mkdir(parents=True)
    rows = []
    for i in range(4):
        name = f"img/{i:05d}.png"
        if i != 3:  # one item has no image on disk
            Image.new("RGB", (10, 10)).save(root / name)
        rows.append({"id": i, "img": name, "label": i % 2, "text": f"meme {i}"})
    for split in ("train.jsonl", "dev.jsonl"):
        (root / split).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return root


def test_resolve_nested_root(memes_dir):
    assert resolve_data_root(memes_dir.parent.parent) == memes_dir
    train, val = find_split_files(memes_dir)
    assert train.name == "train.jsonl" and val.name == "dev.jsonl"


def test_missing_data_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_data_root(tmp_path)


def test_dataset_items(memes_dir):
    ds = HatefulMemesDS(memes_dir / "train.jsonl", memes_dir, FakeTokenizer(), FakeImageProcessor(), max_len=6)
    assert len(ds) == 3  # missing image dropped
    assert ds.labels == [0, 1, 0]
    item = ds[1]
    assert item["input_ids"].shape == (6,) and item["attention_mask"].sum() == 6
    assert item["pixel_values"].shape == (3, 8, 8)
    assert item["label"].item() == 1

    assert ds.text_token_counts() == [6, 6, 6]  # "meme 0" is 6 fake tokens, all real
    short = HatefulMemesDS(memes_dir / "dev.jsonl", memes_dir, FakeTokenizer(), None, max_len=4)
    assert short.text_token_counts() == [4, 4, 4]  # truncated to max_len

    sub = limit(ds, 2)
    assert len(sub) == 2 and sub.labels == [0, 1]
    assert limit(ds, None) is ds


def test_config_overrides():
    cfg = Config().with_overrides(["lr=2e-4", "batch_size=32", "task=binary"])
    assert cfg.lr == 2e-4 and cfg.batch_size == 32
    with pytest.raises(KeyError):
        Config().with_overrides(["nope=1"])
    with pytest.raises(ValueError):
        Config().with_overrides(["lr"])
