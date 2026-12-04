import numpy as np
import torch

from m2fedsa_lc.training import dirichlet_partition, fedavg_modality_aware, modality_group


def test_partition_covers_every_index_once():
    labels = np.array([0] * 60 + [1] * 40)
    parts = dirichlet_partition(labels, num_clients=5, alpha=0.5, seed=0)
    assert len(parts) == 5
    allidx = np.concatenate(parts)
    assert sorted(allidx.tolist()) == list(range(100))
    assert all(len(p) >= 1 for p in parts)


def test_partition_is_seeded():
    labels = np.random.RandomState(0).randint(0, 2, 200)
    a = dirichlet_partition(labels, 4, 0.3, seed=7)
    b = dirichlet_partition(labels, 4, 0.3, seed=7)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_low_alpha_is_more_skewed():
    labels = np.array([0, 1] * 500)

    def mean_skew(alpha):
        parts = dirichlet_partition(labels, 10, alpha, seed=1)
        return np.mean([abs(labels[p].mean() - 0.5) for p in parts])

    assert mean_skew(0.1) > mean_skew(100.0)


def test_modality_groups():
    assert modality_group("vision.ma.down.weight") == "vision"
    assert modality_group("v_compressor.encoder.0.weight") == "vision"
    assert modality_group("classifier_t.bias") == "text"
    assert modality_group("text.ma.up.bias") == "text"
    assert modality_group("vision.ta.down.weight") == "global"
    assert modality_group("fusion.in_proj_weight") == "global"


def test_fedavg_weighted_and_modality_aware():
    global_state = {"fusion.w": torch.zeros(2), "vision.ma.w": torch.zeros(2), "text.ma.w": torch.zeros(2)}
    clients = [
        {k: torch.full((2,), 1.0) for k in global_state},
        {k: torch.full((2,), 3.0) for k in global_state},
    ]
    sizes = [1, 3]

    both = fedavg_modality_aware(global_state, clients, sizes)
    assert torch.allclose(both["fusion.w"], torch.full((2,), 2.5))

    mixed = fedavg_modality_aware(global_state, clients, sizes, ["vision", "text"])
    assert torch.allclose(mixed["fusion.w"], torch.full((2,), 2.5))  # global: everyone
    assert torch.allclose(mixed["vision.ma.w"], torch.full((2,), 1.0))  # only client 0
    assert torch.allclose(mixed["text.ma.w"], torch.full((2,), 3.0))  # only client 1


def test_fedavg_copies_integer_tensors():
    g = {"vision.ma.count": torch.tensor([0])}
    out = fedavg_modality_aware(
        g, [{"vision.ma.count": torch.tensor([5])}, {"vision.ma.count": torch.tensor([9])}], [1, 1]
    )
    assert out["vision.ma.count"].item() == 5
