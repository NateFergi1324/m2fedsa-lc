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
| done | Re-run the 24-run `v3` sweep on an L4 into `MyDrive/m2fedsa_lc_results/results_v3.json`. All 24 runs finished on 2026-12-04. | ~25–40 h, ~75–120 units |
| done | Compare against paper Table 1 (A100 runs). Every centralized mean is within 0.3 pts of the paper, well inside seed noise, so the refactor reproduces the paper. | none |

### v3 findings

Validation AUC. Centralized runs are mean ± std over seeds 42, 123 and 7. Federated runs use 10 clients and one seed (42).

| Method | Paper (A100) | v3 centralized | Fed. β=1.0 | Fed. β=0.5 | Fed. β=0.1 | Drop at β=1.0 / 0.5 / 0.1 (pts) |
|---|---:|---:|---:|---:|---:|---:|
| B1: no compression | 0.6507 ± 0.0107 | 0.6491 ± 0.0101 | 0.6434 | 0.6320 | 0.5320 | 0.57 / 1.70 / 11.71 |
| B2: 8-bit quant. | 0.6006 ± 0.0059 | 0.5988 ± 0.0050 | 0.5808 | 0.5829 | 0.5423 | 1.80 / 1.59 / 5.65 |
| Variant A, k=64 | 0.6309 ± 0.0112 | 0.6281 ± 0.0114 | 0.6127 | 0.6184 | 0.5443 | 1.54 / 0.98 / 8.38 |
| Variant B, K=128 | 0.6195 ± 0.0052 | 0.6179 ± 0.0036 | 0.5999 | 0.6174 | 0.5187 | 1.81 / 0.05 / 9.92 |

- **No method learns at β=0.1.** In all four runs, validation AUC stays between 0.48 and 0.54 in every round, and accuracy is 0.50, so the model predicts a single class. The drops (5.7–11.7 pts) only mirror each method's centralized AUC, so they cannot rank the methods. At β=0.1 most clients hold almost only one class. 18 rounds is also far short of M2FedSA's 300.
- **The VQ robustness claim does not replicate.** Variant B loses only 0.05 pts at β=0.5, as in the paper, but 1.81 pts at β=1.0 (the largest drop of the four) and ends at chance (0.519) at β=0.1. With one federated seed, the β=0.5 and 1.0 gaps are within noise (centralized std is 0.4–1.1 pts). M2, M5 and the Phase 3 extra seeds test this properly.
- **DKTS lift is overstated (M1).** Centralized lift as the code reports it / best Stage-2 AUC − Stage-1 final / best Stage-2 AUC − best Stage-1 AUC: B1 +1.06 / +1.06 / +1.06, B2 +0.91 / +0.88 / +0.69, Variant A +1.41 / +0.65 / +0.16, Variant B +1.34 / +1.34 / +0.80. In 12 of 24 runs (9 of 12 federated) the best checkpoint comes from Stage 1. In Variant A seed 7, the best Stage-2 AUC is 1.3 pts *below* the Stage-1 final AUC, yet the code reports +0.98. At β=0.1 the code reports lifts of +1.35 to +3.96 even though every best checkpoint is from Stage 1.
- **Federated predictions are close to chance (M3).** Federated accuracy is 0.500–0.552 even where AUC is 0.60–0.64.
- **Stage 2 is cut short (C9).** 8 of 24 runs get a single Stage-2 epoch or round: Variant A seeds 42 and 7, Variant A federated at β=0.5 and 1.0, and all four β=0.1 runs.

## Phase 1: measurement fixes (no GPU)

Done on 2026-12-04, in `analysis.py`, `bitrate.py` and `training/evaluation.py`. Training is unchanged: tiny centralized and federated runs give identical losses, AUCs and checkpoints before and after. `m2fedsa-lc analyze` now applies every fix to any results file, including v3. Runs made with this version also record what the v3 file lacks: per-sample dev scores, F1, the predicted-positive rate and real-token bits.

| ID | Status | Fix | Why | Paper affected |
|---|---|---|---|---|
| M1 | done | DKTS lift = best Stage-2 AUC − Stage-1 final AUC, with the max taken over Stage-2 epochs only, recomputed from each run's history. Negative values are reported. The old value stays in `summary.csv` as `dkts_lift_legacy_mean`. | The current `dkts_lift` takes the max over *all* epochs, including the Stage-1 epoch it is compared with, so it can never be negative. | Table 2, RQ3 |
| M2 | done | Report β=0.1 next to β=0.5 and 1.0. The summary, figure and findings all include it; runs whose dev-sample CI includes AUC 0.5 are marked "(chance)". The paper text still needs updating. | v3 already runs β=0.1. In v3 every method is at chance there (AUC 0.52–0.54), and Variant B also drops the most at β=1.0 (see the findings above). | Abstract, Table 1, RQ2 |
| M3 | done | Report accuracy, F1 and the predicted-positive rate next to AUC, and flag runs whose predictions collapse to one class. v3 did not record predictions, so for v3 the analysis lists configs whose accuracy is within 2 pts of always predicting the majority class: 9 of 16, all federated. | Federated validation accuracy is ≈ 0.50. | Table 1 |
| M4 | done (code) | Count only non-padding text tokens in the uplink bits (`uplink_kbits_real`). New runs record it. For v3, run `analyze --data-dir` where the data is, e.g. the Colab analyze cell, which now passes it. **The v3 number is still pending.** | The server masks padding, so it never needs to be sent. Current counts assume all 96 positions. | Table 1 kbits and ratios |
| M5 | done | Mean ± std and a t-interval over seeds, plus a 95% CI over the dev samples for every run: a bootstrap when per-sample scores exist, the Hanley–McNeil approximation otherwise (v3). With scores, a paired bootstrap tests each method against B1 and each federated run against its centralized run. | Several claimed gaps are within seed noise, and federated runs are single-seed. | RQ2 robustness claim |

**What Phase 1 shows on v3:**

- **One run's AUC is only known to about ±4.9 pts.** That is the dev-sample 95% CI (Hanley–McNeil, assuming 250/250 dev classes), and it is larger than every federated drop at β=0.5 and 1.0 (≤1.8 pts). Averaging seeds does not shrink it, because all seeds use the same 500 dev samples. A paired test on the same samples can resolve smaller gaps. v3 lacks the per-sample scores it needs, and v4 will record them.
- **DKTS lift with the M1 definition, centralized:** B1 +1.06, B2 +0.88, Variant A +0.65, Variant B +1.34 pts. The old definition gave Variant A +1.41.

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
| C9 | todo | `stage2_patience_reset` | Reset the early-stopping counter when Stage 2 starts. Today it keeps counting through Stage 1 and is only checked in Stage 2, so a run that peaked early in Stage 1 stops after a single Stage-2 epoch or round (8 of 24 v3 runs, including all four β=0.1 runs). This affects `centralized.py` and `federated.py`. | Alg. 1–2 |
| C8 | todo | `adapter_placement` | Put an MA inside every low-level layer and a TA inside the top high-level layers (Eqs. 1–2), instead of one of each at the cut and the output. This is the largest change: it hooks into the HF Swin/RoBERTa layers and changes trainable parameter counts, so it lands after C1–C7 and C9. | §3.1.3 |

## Phase 3: v4 re-baseline

A `v4` preset runs the v3 configuration with C1–C7 and C9 on.

| Status | Runs | Count | Cost |
|---|---|---|---|
| todo | Centralized: 4 methods × 3 seeds | 12 | ~36 units |
| done | Decide what to do with β=0.1. At 18 rounds and 2 local epochs no method learns (v3). **Decision (2026-12-04): keep β=0.1 and give it more training rounds.** `FederatedConfig.num_rounds` and `stage1_rounds` already exist, so the v4 preset only has to set them for the β=0.1 runs. The exact round count is still open. | — | none |
| todo | Federated: 4 methods × β {0.1, 0.5, 1.0}, seed 42, with more rounds for β=0.1 | 12 | ~70 units at 18 rounds each; the β=0.1 runs cost more in proportion to their extra rounds |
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
| Phase 0 (done) | ~75–120 |
| Phase 3 core (centralized + federated, seed 42) | ~105 |
| A2b DKTS control | ~36 |
| A1 bottleneck sweep | ~45 |
| **Subtotal (roughly the current budget)** | **~260–305** |
| Not yet funded: federated extra seeds, A2, A4, A5 | ~175 more |

Suggested order: Phase 1 (done) → C1–C7 and C9 → Phase 3 core → A2b → A1 → the rest as units allow.
