# Experiment records

This document records reviewed experiment outcomes. The configuration files and
machine-readable `results.json` files are the detailed sources of truth; this
page summarizes the research purpose, result, and interpretation of each run.

## Aligned five-seed baseline comparison

**Status:** complete for clean and fixed-corruption evaluation

**Seeds:** 2024, 2025, 2026, 2027, and 2028

This comparison aligns SR-GNN, deletion-augmented SR-GNN (SR-GNN-DA), and
SASRec with the seeds used by the primary SSL study. Every checkpoint was
selected by validation MRR@20 and evaluated on the clean test set and the same
nine fixed corruption conditions. Values are mean ± sample standard deviation
across the five seeds and are multiplied by 100. The corrupted columns first
average the nine conditions within each seed.

| Dataset | Model | Clean Recall@20 | Clean MRR@20 | Mean corrupted Recall@20 | Mean corrupted MRR@20 |
|---|---|---:|---:|---:|---:|
| Diginetica | SR-GNN | 49.575 ± 0.159 | 17.118 ± 0.037 | 46.379 ± 0.145 | 15.912 ± 0.042 |
| Diginetica | SR-GNN-DA | 49.484 ± 0.186 | 17.044 ± 0.048 | 46.267 ± 0.174 | 15.837 ± 0.047 |
| Diginetica | SASRec | 52.209 ± 0.056 | 17.931 ± 0.040 | 49.370 ± 0.054 | 16.964 ± 0.035 |
| RetailRocket | SR-GNN | 56.115 ± 0.116 | 32.174 ± 0.035 | 53.862 ± 0.090 | 30.829 ± 0.047 |
| RetailRocket | SR-GNN-DA | 56.351 ± 0.133 | 32.177 ± 0.038 | 54.126 ± 0.115 | 30.864 ± 0.067 |
| RetailRocket | SASRec | 58.883 ± 0.121 | 33.705 ± 0.058 | 56.948 ± 0.126 | 32.513 ± 0.047 |

On Diginetica, SR-GNN-DA was below plain SR-GNN on clean MRR@20 in all five
seeds. Its paired mean differences were -0.090 percentage points (pp) for clean
Recall@20, -0.074 pp for clean MRR@20, -0.113 pp for mean corrupted Recall@20,
and -0.075 pp for mean corrupted MRR@20. Deletion augmentation therefore did
not improve Diginetica accuracy or robustness under this protocol.

On RetailRocket, SR-GNN-DA improved clean Recall@20 by 0.236 pp and mean
corrupted Recall@20 by 0.265 pp relative to SR-GNN, with both improvements
appearing in all five paired seeds. Its MRR differences were much smaller and
mixed: +0.003 pp clean and +0.035 pp averaged over corruptions. Its mean
relative degradation was also slightly lower, but this did not hold in every
seed and is not treated as a general robustness guarantee.

SASRec exceeded SR-GNN on clean and mean corrupted Recall@20 and MRR@20 in all
five paired seeds on both datasets. It also had lower relative corruption
degradation in every seed. These results make SASRec the strongest evaluated
accuracy reference, while SR-GNN remains the matched backbone for testing the
graph-SSL intervention.

Seeds 2024--2027 were run on Tesla P100 GPUs with PyTorch 2.4.1+cu121 from
commit `caaf9eb2595c179f7814e38f9707df1a8c6ce404`. Deterministic GPU algorithms
were disabled, matching the existing configurations. Their committed JSON
copies normalize only `config.output_dir` to the repository-relative location;
the untouched CARC records and checkpoints remain in the experiment backups.
The older seed-2028 records provide the fifth measurement and have matching
configurations and artifact checksums, although commit metadata is absent from
several of those older files.

## SR-GNN on Diginetica: seed 2028

**Status:** successful preliminary baseline run (one seed)

**Run date:** 2026-11-06

**Purpose:** verify that the frozen processed-data artifact and the modernized
SR-GNN implementation train and evaluate end to end, and check whether the
result is reasonably close to the published SR-GNN result.

### Reproducibility record

| Field | Value |
|---|---|
| Configuration | [`configs/srgnn_diginetica_global_recursive.toml`](../configs/srgnn_diginetica_global_recursive.toml) |
| Machine-readable result | [`results.json`](../experiments/srgnn_diginetica_global_recursive_seed2028/results.json) |
| Code commit used for the run | `0a5f9a3d545df77b0342fbac3b1f5cef00c5b2de` |
| Dataset repository | `CSCI-566-SB/srgnn-processed-diginetica` |
| Dataset revision | `ac9f069fb5305de9885a566301ddcc8f9317669e` |
| Data protocol | `diginetica_clean_v1` |
| Seed | `2028` |
| Device | CPU |
| Python | 3.12.15 |
| PyTorch | 2.15.0 |
| NumPy | 2.5.4 |

The result file also records SHA-256 checksums for every processed artifact.
Those checksums identify the exact train, validation, test, item-mapping, and
preprocessing-summary files used by the run.

### Model and training settings

| Setting | Value |
|---|---:|
| Hidden/item embedding dimension | 100 |
| GNN propagation steps | 1 |
| Session representation | Hybrid local + attention-weighted global |
| Batch size | 100 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Weight decay | 0.00001 |
| Learning-rate schedule | Multiply by 0.1 every 3 epochs |
| Maximum epochs | 30 |
| Early-stopping patience | 10 epochs |
| Checkpoint selection | Highest validation MRR@20 |
| Evaluation cutoff | 20 |
| PyTorch deterministic algorithms | Disabled |

### Dataset and model scale

| Quantity | Value |
|---|---:|
| Training prefix/target examples | 679,395 |
| Validation prefix/target examples | 44,638 |
| Test prefix/target examples | 60,411 |
| Candidate items | 42,068 |
| Trainable parameters | 4,358,300 |

### Result

Training stopped after epoch 14 because validation MRR@20 had not improved for
10 epochs. Epoch 4 was selected, its checkpoint was restored, and the test set
was evaluated once.

| Split | Recall@20 | MRR@20 |
|---|---:|---:|
| Validation at selected epoch | 50.69% | 17.53% |
| Test using selected checkpoint | 49.55% | 17.11% |

The run took 1,931.99 seconds (about 32 minutes) on CPU. Training loss continued
to fall after epoch 4 while validation metrics declined, so checkpoint selection
and early stopping prevented the final, more overfit model from being reported.

### Comparison with the published SR-GNN result

The SR-GNN paper reports 50.73% P@20 and 17.59% MRR@20 on Diginetica. With one
held-out target per example, the paper's P@20 is equivalent to the Recall@20
reported by this project.

| Result | Recall/P@20 | MRR@20 |
|---|---:|---:|
| Published SR-GNN | 50.73% | 17.59% |
| This run | 49.55% | 17.11% |
| Absolute difference | -1.18 points | -0.48 points |

This is close enough to support the correctness of the baseline, but it is not
an exact reproduction of the paper's dataset protocol. The project artifact
uses recursive frequency filtering and a chronological validation window. The
legacy preprocessing uses a single filtering pass, reports a slightly different
item vocabulary and example counts, and describes a random 10% validation
subset. The project protocol is intentionally frozen so that SR-GNN and later
SSL models can be compared on exactly the same examples.

This run also represents only one random seed, and deterministic PyTorch
algorithms were not forced. It should therefore be treated as a successful
baseline validation run rather than the project's final aggregate result.

The subsequent five-seed comparison retained the configuration's
`deterministic = false` setting and reports the observed variation explicitly.
The exact configuration used by this earlier run remains embedded in its
`results.json`.

Original references:

- [SR-GNN paper](https://arxiv.org/abs/1811.00855)
- [Official SR-GNN implementation](https://github.com/CRIPAC-DIG/SR-GNN)

### Baseline follow-up

The aligned five-seed clean and robustness comparison is recorded above. The
machine-readable results retain the seed, configuration, dataset checksums,
runtime, and available commit metadata for each run.
