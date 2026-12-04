# M2FedSA-LC

**Learned semantic compression for multimodal federated split learning.**

M2FedSA-LC extends M2FedSA (Zhang et al., ICML 2024) by inserting a learned compression module at the uplink cut layer of the U-shaped split-learning architecture. The client sends a compressed code `z = Cθ(F)` instead of the full intermediate features. The server decodes it with `Dϕ` and continues through the high-level encoder, task adapters and multimodal fusion. Training uses M2FedSA's two-stage DKTS objective plus reconstruction and rate terms:

```
ℓ = λ₀(ℓ_ce + ℓ_ce,f) + λ₁ℓ_ftran + λ₂ℓ_dtran + λ₃ℓ_recon + β·ℓ_rate
```

Nathan Ferguson · COMP 5970/6970 · Auburn University

## Results (Hateful Memes, centralized, 3 seeds)

| Method | Uplink / sample | Compression | Val AUC |
|---|---:|---:|---:|
| B1: no compression (M2FedSA) | 4,767.7 kbit | 1× | 0.6507 ± 0.0107 |
| B2: uniform 8-bit quantization | 1,191.9 kbit | 4× | 0.6006 ± 0.0059 |
| Variant A: continuous bottleneck, k=64 | 598.0 kbit | 8× | 0.6309 ± 0.0112 |
| Variant B: VQ codebook, K=128 | 2.04 kbit | 2,333× | 0.6195 ± 0.0052 |

Variant A beats 8-bit quantization at half the rate. Variant B cuts the uplink 2,333× for a 3.1-point AUC drop. The federated runs (10 clients, Dirichlet β ∈ {0.1, 0.5, 1.0}) and the full output are in [`notebooks/M2FedSA_LC_Implementation.ipynb`](notebooks/M2FedSA_LC_Implementation.ipynb), the original notebook this package was refactored from.

## Setup

| Role | Model |
|---|---|
| Vision backbone | Swin-Tiny (`microsoft/swin-tiny-patch4-window7-224`), first 2 of 4 stages on the client |
| Text backbone | RoBERTa-base, first 6 of 12 layers on the client |
| Trainable | Bottleneck adapters (MA client-side, TA server-side), compressors, fusion, heads (~2–3M params) |
| Frozen | Both backbones (~150M params) |
| Dataset | Hateful Memes (8,500 train / 500 dev) |
| Federated | Dirichlet non-IID split, modality-aware FedAvg over the trainable slice only |

Compressors (`--kind`):

| Kind | Module | Sends |
|---|---|---|
| `none` | `IdentityCompressor` | full float32 features |
| `variant_a` | `ContinuousCompressor(k)` | k float32 values per token |
| `variant_b` | `VQCompressor(K)` | one log₂K-bit code index per token |
| `quant` | `UniformQuantizer(bits)` | `bits`-bit integers per feature |
| `rlp` / `pca` | `RandomLinearProjection(k)` | fixed random orthogonal projection to k dims |

## Repository layout

```
src/m2fedsa_lc/
  config.py            Config (all hyperparameters) and FederatedConfig
  data.py              Hateful Memes download, Dataset, DataLoaders
  models/
    adapters.py        MA/TA bottleneck adapters
    backbones.py       Swin / RoBERTa split at the cut layer
    compressors.py     Identity, Variant A, Variant B (VQ), uniform quant, random projection
    m2fedsa_lc.py      Full model: client -> compressor -> server -> fusion
  losses.py            DKTS + CE + reconstruction + rate
  bitrate.py           Uplink bits per sample
  training/
    schedule.py        Warmup + per-stage cosine LR
    centralized.py     Two-stage training loop with early stopping
    federated.py       Dirichlet partition, modality-aware FedAvg, federated loop
    evaluation.py      AUC / accuracy on the fused head
    state.py           Trainable-slice snapshots
  experiments.py       RunSpec, sweep presets (v3, smoke), resumable ResultStore
  analysis.py          Summary table, 3-panel rate-accuracy figure, headline findings
  cli.py               `m2fedsa-lc` command
tests/                 Offline CPU tests on tiny random backbones
notebooks/             run_on_colab.ipynb (GPU launcher) and the original notebook, with outputs
```

## Install

Python 3.10+. Full runs need a CUDA GPU. Without one, use the Colab notebook below. The reported results used a Colab A100. The tests run on any CPU.

```bash
git clone https://github.com/NateFergi1324/m2fedsa-lc.git
cd m2fedsa-lc
pip install -e ".[data,dev]"
```

## Data

The package downloads the Kaggle mirror of Hateful Memes (about 3.4 GB). Put your Kaggle API token in `~/.kaggle/kaggle.json`, or set `KAGGLE_USERNAME` and `KAGGLE_KEY`, then:

```bash
m2fedsa-lc download-data --dest data/hateful_memes
```

Any folder with `train.jsonl`, `dev.jsonl` and `img/` works. Pass it with `--data-dir` or set `M2FEDSA_DATA`.

## Usage

Check every code path (1+1 epochs each for B1, Variant A, Variant B, and a 3-client federated run):

```bash
m2fedsa-lc smoke --data-dir data/hateful_memes
```

Reproduce the full v3 sweep (24 runs). It resumes from `results/results_v3.json` if interrupted:

```bash
m2fedsa-lc sweep --preset v3 --data-dir data/hateful_memes --out-dir results
```

Run a single configuration:

```bash
m2fedsa-lc run --kind variant_b --K 512 --seed 42
```

```bash
m2fedsa-lc run --kind variant_a --k 32 --federated --num-clients 10 --alpha 0.1
```

Override any `Config` field with `--set`:

```bash
m2fedsa-lc run --kind quant --bits 4 --set lambda_3=0.5 --set batch_size=32
```

Summarize results into `summary.csv`, `rate_accuracy.png/.pdf` and the headline findings:

```bash
m2fedsa-lc analyze results/results_v3.json --out-dir results --data-dir data/hateful_memes
```

The findings report the DKTS lift as best Stage-2 AUC minus the Stage-1 final AUC, accuracy next to AUC, and a 95% confidence interval over the dev samples for every run, with paired tests where runs stored per-sample scores. `--data-dir` is optional: it reads the dev captions to count the uplink bits for real (non-padding) text tokens only, and the exact dev class counts. See Phase 1 in [ROADMAP.md](ROADMAP.md).

For a quick local check on CPU, add `--limit-train 64 --limit-val 32 --set num_workers=0`.

### On a Colab GPU (no local CUDA needed)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NateFergi1324/m2fedsa-lc/blob/main/notebooks/run_on_colab.ipynb)

[`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb) clones this repo onto a Colab GPU runtime, downloads the data and runs the smoke test, the sweep and the analysis. Results go to Google Drive, so a disconnected sweep resumes where it stopped. Before running it:

1. Choose **Runtime → Change runtime type → GPU**.
2. Add `KAGGLE_USERNAME` and `KAGGLE_KEY` as Colab secrets (the key icon in the sidebar).

## Tests

```bash
pytest
```

The tests build tiny randomly initialized Swin and RoBERTa models, so they run on CPU in about 20 seconds without downloading weights. They cover every compressor, both loss stages, the LR schedule (checked against the values the notebook printed), partitioning, FedAvg, centralized and federated training, sweep resume and the analysis figure.

## Notes on the refactor

* `Config` defaults are the values the v3 runs actually used. In the notebook, the learning rate (1e-4), AdamW weight decay (0.01), 6+10 epochs and early-stopping patience were hard-coded in the training loop, and the `Config` fields with different values were never read.
* Model attribute names, and so state-dict keys, are unchanged from the notebook. The modality-aware FedAvg grouping depends on them.
* The package was checked against the notebook's own code on tiny backbones. Weights, forward outputs, both loss stages, VQ codebook updates, the LR schedule, Dirichlet partitions and FedAvg all match exactly.

## Roadmap

Planned fixes, the open ablations (A1–A5), the modality-specific compressors (Variant C and C+) and the compute budget are tracked in [ROADMAP.md](ROADMAP.md).

## Reference

M2FedSA: Zhang et al., ICML 2024. This project builds on its U-shaped split architecture, DAFS adapters and DKTS losses.
