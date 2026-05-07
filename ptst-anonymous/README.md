# PtST — anonymized code release

Reference implementation for the paper *Prompt-tuned Spatial
Transcriptomics: gene-foundation-model conditioning of H&E*. This
repository is the **anonymized review-only release**: it contains the
model code, configs, training/evaluation entry points, and metric
implementations needed to reproduce all results in the main paper from
the appropriate inputs. We do not redistribute any pretrained foundation
model checkpoints or any cohort data — see *Data and pretrained weights*
below.

```
ptst-anonymous/
├── README.md
├── requirements.txt
├── configs/                # one YAML per six-variant grid row
│   ├── ptst_prefix.yaml
│   ├── ptst_anchor.yaml
│   ├── ptst_visual.yaml
│   └── ptst_full.yaml
├── models/
│   ├── ptst.py             # PtSTPrefix and PtSTGene model classes
│   ├── perceiver.py        # Perceiver Resampler (visual-prefix builder)
│   ├── cross_attention.py  # gated cross-attention adapter
│   ├── decoder.py          # 1-layer GeneJoint decoder + scalar head
│   └── anchor_mask.py      # anchor-aware self-attention mask builder
├── train.py                # training entry point (single-GPU and DDP)
├── eval.py                 # evaluation entry point + GPC export
├── data/
│   ├── dataset.py          # spot-level Dataset over precomputed tokens
│   └── preprocessing.py    # log1p, panel filter, zero-variance handling
├── metrics/
│   ├── pcc.py              # per-gene / macro / top-K PCC
│   └── gpc.py              # Gene Pathway Coherence (per-slide + cohort-pooled)
└── splits/
    ├── hest_strict2f.json           # HEST patient-disjoint split manifest stub
    └── stimage_slide_disjoint.json  # STImage slide-disjoint split manifest stub
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python ≥ 3.10 and CUDA-enabled PyTorch ≥ 2.1 are required.

## Six-variant component grid

The four configs in `configs/` correspond to four named rows of the
six-variant grid in the paper. The remaining two rows can be reproduced
by toggling flags inside `configs/ptst_full.yaml`:

| Variant            | Config                  | `flamingo_layers` | `use_visual_prompt` | `use_anchor_mask` | `prefix_in_seq` |
|--------------------|-------------------------|-------------------|---------------------|-------------------|-----------------|
| PtST-Prefix        | `ptst_prefix.yaml`      | —                 | —                   | —                 | true            |
| PtST-Prompt        | (toggle)                | `[]`              | `true`              | `false`           | `true`          |
| PtST-Anchor        | `ptst_anchor.yaml`      | `[]`              | `true`              | `true`            | `true`          |
| PtST-Visual        | `ptst_visual.yaml`      | `[4, 7, 11]`      | `false`             | `false`           | `false`         |
| PtST-VisualPrompt  | (toggle)                | `[4, 7, 11]`      | `true`              | `false`           | `true`          |
| PtST-Gene (full)   | `ptst_full.yaml`        | `[4, 7, 11]`      | `true`              | `true`            | `true`          |

`PtST-Prefix` uses the dedicated `PtSTPrefix` class (no anchor wiring at
all); the other five variants are all instances of `PtSTGene` with
different constructor flags.

## How to run

```bash
# single-GPU
python train.py --config configs/ptst_full.yaml

# 8-GPU DDP
torchrun --nproc_per_node=8 train.py --config configs/ptst_full.yaml

# evaluation (writes per-cohort predictions + metrics + GPC)
python eval.py --config configs/ptst_full.yaml \
               --ckpt ./runs/ptst_full_hest_pan_seed0/best_model.pt
```

## Data and pretrained weights

We do not redistribute either of the following — both must be obtained
from their original sources and the paths in the configs updated:

* **HEST-1k** spatial transcriptomics dataset
  (Visium + matched H&E across multiple cancer cohorts). Used for the
  HEST pan-cancer and per-cancer benchmarks.
* **STImage-1k4M** spatial transcriptomics dataset
  (Visium across multiple organs). Used for the STImage pan-organ and
  per-organ benchmarks.
* **Virchow2** pathology foundation model (frozen). Patch tokens for
  every Visium spot are precomputed offline once and cached as a
  consolidated memory-mapped file; the visual encoder never runs in the
  training loop.
* **scGPT-spatial** gene foundation model (frozen). Provides
  `gene_encoder`, `value_encoder`, and `transformer_encoder` that PtST
  consumes through `models.ptst.load_scgpt_model` (a stub that the user
  must wire to the upstream loader).
* **MSigDB Hallmark gene sets** (50 pathways) for GPC and pathway-level
  analyses.

## Pretraining-overlap disclosure

Two of the comparator methods reported in the paper share pretraining
data with our HEST evaluation cohorts. **HistoPrism** is pretrained on
the full HEST v1.1.0 corpus (HEST-1k); seven of our nine HEST cohorts
match its pretraining cancer types (CCRCC, COAD, IDC, PAAD, PRAD), and
the remaining two (BLCA, EPM) are nevertheless members of HEST-1k and
may have been seen at training time. **STPath (STFM)** is a zero-shot
foundation model pretrained on the union of HEST-1k and STImage-1k4M
(with downstream-evaluation samples removed per the original paper).
Because both methods' pretraining corpora overlap our HEST evaluation
set, we exclude both from bold/underline ranking on HEST and report
their numbers for transparency only. On STImage-1k4M, HistoPrism is
treated as a fair comparator (it does not use STImage); STPath is
conservatively kept overlap-flagged because its pretraining set
includes STImage-1k4M.

## What is and is not in this release

In:

* Full PtST model code (`models/`), with the six-variant grid realised
  through constructor flags.
* The exact loss (`huber + λ_P (1 − PCC)`, `λ_P=0.5`, `δ=1.0`),
  optimiser (AdamW, lr=5e-5, weight decay=0.01, cosine + 1-epoch
  warmup), batch / precision / gradient-clipping settings used in the
  paper.
* The metrics used in the paper: per-gene / macro / top-50 PCC, and
  Gene Pathway Coherence (both per-slide and cohort-pooled
  approximations).

Not in:

* Any cohort data, raw counts, or precomputed visual tokens.
* Pretrained foundation-model weights (Virchow2, scGPT-spatial,
  HistoPrism, STPath).
* The internal training-orchestration scripts used to run our full
  sweep (~300–350 GPU-hours on 8× NVIDIA RTX PRO 6000 Blackwell).
  Each model can be reproduced from a single config + the entry point
  in `train.py`.

## Reproducibility

* Three random seeds `{0, 1, 42}` per configuration, reported as
  mean ± std.
* HEST: patient-disjoint splits when patient IDs are available
  (`splits/hest_strict2f.json` provides the manifest schema; populate
  with your local paths).
* STImage: slide-disjoint splits (`splits/stimage_slide_disjoint.json`).
* All comparisons are paired at the (cohort, seed) level.

## License

This anonymized release is provided for the sole purpose of NeurIPS
peer review. Please do not redistribute. The final, deanonymized
release will follow the camera-ready version, subject to dataset
licence requirements.
