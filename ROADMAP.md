# Roadmap

**Goal:** turn the course-project results into a study ready for a workshop submission.

1. Fix the measurement and fidelity problems found when the code was checked against the paper.
2. Re-run the baselines.
3. Run the open ablations A1–A5.
4. Extend Variant C to compressor designs specific to each modality.

Status values: `todo`, `running`, `done`. Cost estimates assume a Colab Pro L4 at about 1 h per centralized run and 2–2.5 h per federated run, under 3 compute units per hour.

## Ground rules

- **Work happens on `dev`; `main` stays stable.** All roadmap work is pushed to the `dev` branch. `main` only receives merges from `dev` when no sweep is running, because the Colab notebook clones `main` and runs `git pull` every time a session resumes. Changing `main` mid-sweep would mix two versions of the code in one results file.
- **Behavior changes go behind flags.** Every behavior change lands behind a `Config` flag whose default reproduces v3 exactly. With defaults, the parity check (package vs. the original notebook code) must still pass.
- **New behavior gets its own preset.** It runs under a new sweep preset (`v4`, `a1`, …) with its own results file, never appended to `results_v3.json`.
- **Every change gets a test.** Each fix or feature adds a unit test on the tiny CPU backbones in `tests/`.

## Phase 0: fresh v3 baseline

| Status | Item | Cost |
|---|---|---|
| running | Re-run the 24-run `v3` sweep on an L4 into `MyDrive/m2fedsa_lc_results/results_v3.json` | ~25–40 h, ~75–120 units |
| todo | Compare against paper Table 1 (A100 runs). Differences within seed noise confirm the refactor reproduces the paper. | none |

## Phase 1: measurement fixes (no GPU)

These are changes to `analysis.py` and `bitrate.py`. M1–M3 and M5 are recomputed from the per-epoch history already stored in the Phase 0 results file. M4 needs the tokenizer and dev captions, but no GPU.

| ID | Status | Fix | Why | Paper affected |
|---|---|---|---|---|
| M1 | todo | DKTS lift = best Stage-2 AUC − Stage-1 final AUC, with the max taken over Stage-2 epochs only. Report negative values. | The current `dkts_lift` takes the max over *all* epochs, including the Stage-1 epoch it is compared with, so it can never be negative. | Table 2, RQ3 |
| M2 | todo | Report β=0.1 next to β=0.5 and 1.0. | v3 already runs β=0.1. There Variant B drops 8.6 pts, about as much as the other methods. | Abstract, Table 1, RQ2 |
| M3 | todo | Report accuracy and F1 next to AUC. Flag runs whose predictions collapse to one class. | Federated validation accuracy is ≈ 0.50. | Table 1 |
| M4 | todo | Count only non-padding text tokens in the uplink bits. | The server masks padding, so it never needs to be sent. Current counts assume all 96 positions. | Table 1 kbits and ratios |
| M5 | todo | Mean ± std over seeds plus a bootstrap CI over the 500 dev samples. | Several claimed gaps are within seed noise, and federated runs are single-seed. | RQ2 robustness claim |

## Phase 2: correctness fixes (behind flags)

| ID | Status | Proposed flag | Fix | Paper ref |
|---|---|---|---|---|
| C1 | todo | `stage1_decoupled` | Stage 1 updates client parameters (MA, θc, Cθ/Dϕ) with ℓce only, and server parameters (TA, fusion, θfc) with ℓce,f only. Today both losses are summed into one backward pass. | §3.1.5 |
| C2 | todo | `rate_mode` | Variant B: use the entropy of batch codebook usage (soft assignments) as ℓ_rate, so β actually trains, and also report entropy-coded bits. Variant A: drop the constant k term. Today ℓ_rate is a constant with no gradient. | Eq. 9 |
| C3 | todo | `quant_ste` | Use a straight-through estimator for uniform quantization, so B2's client adapter gets task gradients instead of only the reconstruction loss. | §5.1 (B2) |
| C4 | todo | `stage_switch` | Switch to Stage 2 when ζ = σ/μ of ℓce,f over the last 10 epochs or rounds falls below 0.3, with min/max bounds. Today the switch happens after a fixed 6 epochs or 8 rounds. | §3.1.5, Alg. 1–2 |
| C5 | todo | `ftran_mode` | Compare `v_proj(F̈_v)` with its half of F̃, which lives in the same 256-d space, instead of mean-pooling 768→256 by consecutive triples. | Eq. 4 |
| C6 | todo | `freeze_backbone_dropout` | Keep the frozen backbone layers in eval mode during training. | — |
| C7 | todo | `selection_split` | Hold out ~10% of train for early stopping and model selection, and report dev as the test score. Today the same 500 dev samples are used both to pick the best epoch and to report it. | §4.2 |
| C8 | todo | `adapter_placement` | Put an MA inside every low-level layer and a TA inside the top high-level layers (Eqs. 1–2), instead of one of each at the cut and the output. This is the largest change: it hooks into the HF Swin/RoBERTa layers and changes trainable parameter counts, so it lands after C1–C7. | §3.1.3 |

## Phase 3: v4 re-baseline

A `v4` preset runs the v3 configuration with C1–C7 on.

| Status | Runs | Count | Cost |
|---|---|---|---|
| todo | Centralized: 4 methods × 3 seeds | 12 | ~36 units |
| todo | Federated: 4 methods × β {0.1, 0.5, 1.0}, seed 42 | 12 | ~70 units |
| todo | Federated extra seeds (123, 7) for B1 and Variant B × 3 β. This properly tests the VQ robustness claim. | 12 | ~70 units |

## Phase 4: ablations from the proposal

| ID | Status | Question | Runs | Cost | Code needed |
|---|---|---|---|---|---|
| A1 | todo | Rate–accuracy curve: k ∈ {32, 64, 128, 256}, K ∈ {128, 512, 2048}, 3 seeds | 15 new | ~45 units | Preset only |
| A2 | todo | Stage compatibility: train the compressor from Stage 1 vs. insert it at Stage 2 (warm start) | 6 | ~18 units | `compressor_start_stage` flag |
| A2b | todo | DKTS control: Stage-1 objective for all 16 epochs with the same LR restart, to separate DKTS from extra training | 12 | ~36 units | Flag to keep DKTS off |
| A3 | todo | Aggregation policy: intra-modality vs. global averaging for Cθ/Dϕ; VQ codebook strategy (average, server-owned, frozen after Stage 1) | TBD | TBD | Vision-only and text-only clients |
| A4 | todo | Sensitivity to λ₃, β (after C2), the commitment weight, and federated Stage-2 DKTS weights | ~20 | ~60 units | Preset only |
| A5 | todo | **Variant C:** different sizes per modality, e.g. (k_v, k_t) = (32, 128), (128, 32); (K_v, K_t) likewise | ~9 | ~27 units | `build_compressor_pair` with separate vision/text kwargs |

## Phase 5: Variant C+, compressor designs specific to each modality

Variant C (A5) changes only the compressor *size* per modality. C+ changes the *architecture* to fit each modality's structure. It is evaluated at matched bits against Variants A, B and C on the A1 curve.

| ID | Status | Modality | Design |
|---|---|---|---|
| V1 | todo | Vision | The cut layer is a 14×14 grid of 384-d Swin tokens. A strided-conv encoder downsamples it to 7×7 (or 4×4) before the bottleneck or VQ, and a transposed-conv decoder restores 14×14 for the server's Swin stages. This uses spatial redundancy that the per-token MLP and VQ ignore. |
| V2 | todo | Text | Send only real tokens (M4), then add learned token reduction: client-side cross-attention to m latent queries, and server-side position-query cross-attention to rebuild the sequence for the remaining RoBERTa layers. |
| V3 | todo | Both | Residual or product VQ for finer rate steps. |
| V4 | todo | Both | Entropy coding of VQ indices, so reported bits reflect actual code usage (pairs with C2). |
| V5 | todo | Both | One model trained for several rates. |

## Phase 6: scale and generalization (paper future work)

| Status | Item |
|---|---|
| todo | Datasets: MM-IMDB (multi-label; the `multilabel` task path exists), MELD, Epic-Kitchens-100, Moments in Time (these need audio and video backbones) |
| todo | 50–100 clients, partial participation, longer training (M2FedSA uses 300 rounds) |
| todo | Downlink compression of {F̈}, F̃ and ŷf |
| todo | Lower DKTS weights in federated Stage 2 (paper §5.5) |
| todo | Privacy: whether compression reduces leakage through smashed data (paper ref. [16]) |

## Compute budget

About 290 Colab Pro compute units are available.

| Item | Units |
|---|---|
| Phase 0 (running) | ~75–120 |
| Phase 3 core (centralized + federated, seed 42) | ~105 |
| A2b DKTS control | ~36 |
| A1 bottleneck sweep | ~45 |
| **Subtotal (roughly the current budget)** | **~260–305** |
| Not yet funded: federated extra seeds, A2, A4, A5 | ~175 more |

Suggested order: Phase 1 (free) → C1–C7 → Phase 3 core → A2b → A1 → the rest as units allow.
