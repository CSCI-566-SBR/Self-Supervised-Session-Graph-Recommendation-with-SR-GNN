# Self-Supervised Session-Graph Recommendation with SR-GNN

A controlled study of session-based recommendation under clickstream noise,
comparing graph and sequential models with supervised augmentation and
recency-aware contrastive learning.

**University of Southern California · CSCI-566 · Fall 2026**

[Final report](final-report/README.md) ·
[Report source](final-report/main.tex) ·
[Poster](final-poster/CSCI%20566%20Poster.pdf) ·
[Results and interpretation](docs/ssl.md) ·
[Experiment records](experiments/)

## Overview

Session recommenders predict the next item from a short browsing history,
often without a persistent user profile. Missing clicks remove context, while
unrelated clicks can distort the inferred intent. This project asks whether
contrastive training that preserves recent interactions can make SR-GNN more
accurate or less sensitive to these changes.

The completed study includes **69 training runs** on **Diginetica** and
**RetailRocket**: six primary models across five seeds (2024–2028), plus nine
supporting ablations. Every run is evaluated on the clean test set and nine
fixed corruption conditions, giving **690 clean/noisy evaluations**.

## Key findings

- **SASRec is the strongest reference.** It achieves higher clean and mean
  corrupted Recall@20 and MRR@20 than SR-GNN in every paired seed on both datasets.
- **SSL has a small, repeatable RetailRocket Recall benefit.** Unmasked Recency
  improves clean Recall by **0.196 percentage points** and mean corrupted Recall
  by **0.203 points**, with gains in all five seeds. Mean MRR does not improve.
- **Masking recovers much of the Diginetica SSL penalty.** Masked Recency gains
  **0.303 points of clean MRR** over Unmasked Recency, but remains near or below
  plain SR-GNN rather than establishing an improvement over it.
- **Recency weighting has no consistent advantage over uniform sampling.**
  Simple supervised deletion augmentation also produces slightly larger
  RetailRocket Recall gains than the tested SSL intervention.
- **Substitution is substantially more damaging than deletion.** The results
  support dataset- and metric-dependent effects, not a general SSL accuracy or
  robustness advantage.

![SR-GNN noise sensitivity on Diginetica and RetailRocket](final-report/figures/noise-sensitivity.png)

*Relative Recall@20 degradation of plain SR-GNN under fixed test corruptions.
Error bars show sample standard deviation across five training seeds.*

### Primary clean-test results

Values are **mean ± sample standard deviation** across seeds 2024–2028,
multiplied by 100. Differences between displayed scores are percentage points.

| Model | Diginetica Recall@20 | Diginetica MRR@20 | RetailRocket Recall@20 | RetailRocket MRR@20 |
|---|---:|---:|---:|---:|
| SR-GNN | 49.575 ± 0.159 | 17.118 ± 0.037 | 56.115 ± 0.116 | 32.174 ± 0.035 |
| SR-GNN-DA | 49.484 ± 0.186 | 17.044 ± 0.048 | 56.351 ± 0.133 | 32.177 ± 0.038 |
| SASRec | **52.209 ± 0.056** | **17.931 ± 0.040** | **58.883 ± 0.121** | **33.705 ± 0.058** |
| Unmasked Recency SSL | 49.146 ± 0.083 | 16.795 ± 0.086 | 56.311 ± 0.179 | 32.172 ± 0.077 |
| Masked Recency SSL | 49.461 ± 0.166 | 17.098 ± 0.038 | 56.269 ± 0.158 | 32.174 ± 0.057 |
| Masked Uniform SSL | 49.524 ± 0.120 | 17.092 ± 0.013 | 56.266 ± 0.122 | 32.178 ± 0.053 |

See the [full five-seed summary](final-report/primary-summary.csv) for corrupted
scores and relative degradation, and the [paired effects](final-report/paired-effects.csv)
for comparisons within matching seeds. The nine conditions are averaged within
each seed before aggregation. No formal significance or equivalence tests are claimed.

## Models and experimental scope

| Model / variant | Training approach | Evaluation scope |
|---|---|---|
| **SR-GNN** | Directed session graphs, gated propagation, and a local/global session readout; next-item loss only. | Five seeds on both datasets. |
| **SASRec** | Causal self-attention over ordered prefixes, adapted to full-catalog next-item prediction. | Five seeds on both datasets. |
| **SR-GNN-DA** | SR-GNN trained on fixed, offline click-deletion-augmented prefixes; no contrastive loss. | Five seeds on both datasets. |
| **Unmasked Recency SSL** | Clean recommendation loss plus InfoNCE on recency-weighted edge-deletion views; all pairs enter SSL. | 20% nearest: five seeds on both datasets; additional Diginetica settings at seed 2028. |
| **Masked Recency SSL** | Recency-weighted views with identical graph pairs excluded from InfoNCE. | 20% nearest: five seeds on both datasets. |
| **Masked Uniform SSL** | The same masking rule, with uniformly sampled transition deletions. | 20% nearest: five seeds on both datasets. |
| **Unmasked Uniform SSL** | Uniform edge-deletion views without identical-pair masking. | Diginetica, seed 2028: 10%/20% × nearest/stochastic rounding. |
| **Masked Recency Substitution** | Earlier clicks replaced with training-vocabulary items; final click protected and graphs rebuilt. | 20% nearest: seed 2028 on both datasets. |

The SSL variants share the existing SR-GNN parameters across a clean graph and
two augmented views. Recommendation loss uses every clean example; only the
contrastive branch uses augmented graphs and optional identical-pair masking:

```text
Clean prefix ─┬─ Clean graph → Shared SR-GNN → Recommendation loss
              └─ Two views  → Shared SR-GNN → Pair selection → InfoNCE loss

Total loss = Recommendation loss + λ × InfoNCE loss
```

Both uniform and recency edge deletion protect the final observed transition
and use matched requested edit counts. The primary SSL settings are a **20%
budget**, **nearest rounding**, **γ = 2**, **λ = 0.01**, and **τ = 0.2**.
Masked InfoNCE retains only pairs whose graph inputs differ, filters both axes
of the similarity matrix, and scales the loss by the eligible-pair fraction.
Inference uses the ordinary SR-GNN recommendation path.

## Quick start

### 1. Set up the environment

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
The repository pins the Python version and dependencies through
`.python-version` and `uv.lock`.

```bash
git clone https://github.com/CSCI-566-SBR/Self-Supervised-Session-Graph-Recommendation-with-SR-GNN.git
cd Self-Supervised-Session-Graph-Recommendation-with-SR-GNN
uv sync --frozen
```

### 2. Download the processed datasets

Frozen artifacts are hosted by the [CSCI-566-SB Hugging Face organization](https://huggingface.co/CSCI-566-SB).
Access to the private datasets requires an authorized account. Authenticate,
then download the pinned Diginetica and RetailRocket snapshots:

```bash
uv run --frozen hf auth login
uv run --frozen bash scripts/download_data.sh all
```

For raw-data preprocessing, dataset revisions, and the shared artifact format,
see the [data pipeline](docs/data_pipeline.md) and
[processed-data interface](docs/processed_data_interface.md).

### 3. Train and evaluate

This example trains Masked Recency SSL on Diginetica and evaluates the selected
checkpoint on clean data and all nine corruption conditions. It uses a separate
output directory to preserve the published seed-2028 results.

```bash
uv run --frozen python scripts/train.py \
  --config configs/srgnn_ssl_diginetica_final_recency_masked.toml \
  --seed 2028 \
  --output-dir experiments/srgnn_ssl_diginetica_reproduction_seed2028

uv run --frozen python scripts/evaluate_robustness.py \
  --config configs/eval_robustness_srgnn_ssl_diginetica_final_recency_masked.toml \
  --output-dir experiments/srgnn_ssl_diginetica_reproduction_seed2028
```

Training selects the checkpoint with the highest **validation MRR@20** and
evaluates the clean test set after restoring it. Robustness evaluation reuses
that checkpoint across the fixed noisy conditions. Each experiment produces:

```text
experiments/<run-name>/
├── best_model.pt
├── results.json
└── robustness_results.json
```

Training requires a new output directory; choose another name when repeating
the example. Checkpoints are excluded from Git. Other model and dataset
configurations are available in [`configs/`](configs/).

### 4. Run tests

```bash
uv run --frozen python -m unittest discover -s tests -v
```

## Evaluation protocol

- **Data splits:** complete sessions are assigned chronologically before
  prefix expansion. Validation/test windows are seven days each for Diginetica
  and fourteen days each for RetailRocket. The item vocabulary comes from
  training data; recursive frequency filtering precedes the split.
- **Fixed targets and noise:** only observed prefixes are corrupted. The
  held-out next-item targets and evaluation populations stay fixed across
  deletion, substitution, and mixed noise at 5%, 10%, and 20%.
- **Ranking:** Recall, MRR, and NDCG are evaluated at 10 and 20 against the
  full known catalog. Previously clicked items remain eligible because repeat
  clicks are valid targets.
- **Robustness:** absolute corrupted accuracy and relative degradation from
  each model's clean score are reported separately. Higher noisy accuracy does
  not automatically imply better retention.

The [final report](final-report/README.md) documents the preprocessing
qualifications, short-prefix safeguards, masking confounds, and reproducibility
limitations alongside the complete results.

## Repository guide

| Location | Contents |
|---|---|
| [`src/recsys/`](src/recsys/) | Data pipeline, model implementations, training, and evaluation. |
| [`configs/`](configs/) | Training and robustness-evaluation TOML configurations. |
| [`experiments/`](experiments/) | Per-run JSON results and retained baseline diagnostics. |
| [`final-report/`](final-report/README.md) | LaTeX report, figures, tables, and numerical supplement. |
| [`final-poster/`](final-poster/) | Final presentation poster. |
| [`docs/ssl.md`](docs/ssl.md) | Cross-dataset SSL results, ablations, and interpretation. |
| [`docs/baseline.md`](docs/baseline.md) | SR-GNN implementation and model integration. |
| [`scripts/README.md`](scripts/README.md) | Training, evaluation, and plotting utilities. |
| [`scripts/slurm/README.md`](scripts/slurm/README.md) | CARC execution and multi-seed launchers. |
| [`tests/`](tests/) | Unit and integration tests. |

The report can be read and its tables inspected without private datasets or
model checkpoints. To build the PDF, follow the [report instructions](final-report/README.md);
compiled report PDFs are not tracked in Git. Raw datasets and generated data
artifacts are also excluded.

## Team

Alekhya Nadimpalli · Bhaskar Mahajan · Rylan Nathan Lewis · Shwetha Sadanand · Yash Jain

Individual contributions are documented in the report's
[team contribution statement](final-report/contributions.tex).
