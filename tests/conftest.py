"""Shared fixtures: tiny randomly initialised Swin/RoBERTa so tests run offline on CPU."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from m2fedsa_lc.config import Config
from m2fedsa_lc.models import M2FedSA_LC, RobertaSplit, SwinSplit, build_compressor_pair

IMAGE_SIZE = 64
SEQ_LEN = 12
VOCAB = 100


def tiny_swin():
    from transformers import SwinConfig, SwinModel

    torch.manual_seed(0)
    return SwinModel(
        SwinConfig(
            image_size=IMAGE_SIZE,
            patch_size=4,
            embed_dim=16,
            depths=[1, 1, 1, 1],
            num_heads=[1, 1, 1, 1],
            window_size=2,
        )
    )


def tiny_roberta():
    from transformers import RobertaConfig, RobertaModel

    torch.manual_seed(0)
    return RobertaModel(
        RobertaConfig(
            vocab_size=VOCAB,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            max_position_embeddings=SEQ_LEN + 4,
        ),
        add_pooling_layer=False,
    )


def tiny_model_builder(cfg: Config, kind: str, **kw) -> M2FedSA_LC:
    v_fn, t_fn = build_compressor_pair(kind, **kw)
    return M2FedSA_LC(
        cfg,
        v_fn,
        t_fn,
        vision=SwinSplit(tiny_swin(), cfg.vision_client_frac, cfg.adapter_dim),
        text=RobertaSplit(tiny_roberta(), cfg.text_client_frac, cfg.adapter_dim),
    )


class SyntheticMemes(Dataset):
    """Random image/text tensors with alternating binary labels."""

    def __init__(self, n: int = 16, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.pixels = torch.randn(n, 3, IMAGE_SIZE, IMAGE_SIZE, generator=g)
        self.ids = torch.randint(3, VOCAB, (n, SEQ_LEN), generator=g)
        self.mask = torch.ones(n, SEQ_LEN, dtype=torch.long)
        self.mask[:, SEQ_LEN // 2 :] = 0
        self._labels = [i % 2 for i in range(n)]

    @property
    def labels(self) -> list[int]:
        return self._labels

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, i):
        return {
            "pixel_values": self.pixels[i],
            "input_ids": self.ids[i],
            "attention_mask": self.mask[i],
            "label": torch.tensor(self._labels[i], dtype=torch.long),
        }


@pytest.fixture
def cfg() -> Config:
    return Config(
        adapter_dim=8,
        fusion_dim=16,
        batch_size=4,
        num_workers=0,
        stage1_epochs=1,
        stage2_epochs=1,
        patience=99,
        eval_train_subset=4,
    )


@pytest.fixture
def loaders(cfg):
    train = DataLoader(SyntheticMemes(16, seed=0), batch_size=cfg.batch_size, shuffle=True)
    val = DataLoader(SyntheticMemes(8, seed=1), batch_size=cfg.batch_size)
    return train, val


@pytest.fixture
def device() -> torch.device:
    return torch.device("cpu")
