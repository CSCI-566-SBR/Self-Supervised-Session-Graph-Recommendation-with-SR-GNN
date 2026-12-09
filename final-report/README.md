# Final report — editable LaTeX / Overleaf source

**Start with `main.tex`.** This is the requested research-paper version, using the same ACL preprint style as `midterm-report/main.tex`. The editable LaTeX source, style files, bibliography, tables, and figures are tracked directly in this directory. Once the report is finalized, sync these files to Overleaf and select `main.tex` as the main document, with pdfLaTeX. No Python, dataset access, or model training is needed to compile the included tables and figures.

The checked layout has **10 main-text pages**, followed by references, **one contribution page**, and appendices. A compiled final-report PDF is not tracked in Git. Compile `main.tex` in Overleaf or locally to generate `main.pdf`, and review the layout after edits.

The PDF at the repository root (`Self_Supervised_Session_Graph_Recommendation_with_SRGNN.pdf`) is the original proposal, not the final report. Earlier Markdown/HTML drafts are retained for continuity.

## Edit the report

- `sections/`: abstract, introduction, related work, data/perturbations, models/method, experiments, primary results, supporting ablations, discussion, conclusion.
- `contributions.tex`: five-row contribution table. All five contribution descriptions are filled in. Rylan's and Yash's descriptions are grounded in the reviewed commit/PR history; the user confirmed approval and requested recording group agreement dated December 6, 2026. The repository identifies Alekhya Nadimpalli, Bhaskar Mahajan, Rylan Nathan Lewis, Shwetha Sadanand, and Yash Jain. The author list contains these five members.
- `appendices.tex`: all 69 canonical runs, secondary metrics, condition-level backbone results, prefix-length evaluation, ablations, diagnostics, timing, historical checks, and provenance.
- `tables/`: editable LaTeX tables generated from audited numerical exports.
- `references.bib`: cited research papers; `acl.sty` and `acl_natbib.bst` are bundled from the midterm.
- `figures/`: publication figures; PNGs compile directly and corresponding SVGs remain editable.

The contribution statement records group agreement and the date provided through the user's confirmation. Before submission, review the final statement and PDF together. Recompile after edits because pagination can change. Nothing is committed or pushed by report generation.

## Coverage and interpretation

There are 60 primary runs: six models on two datasets, seeds 2024–2028. The models are SR-GNN, SASRec, SR-GNN-DA, Unmasked Recency 20%, Masked Recency 20%, and Masked Uniform 20% (primary SSL uses nearest rounding).

All nine additional seed-2028 experiments are included: four Diginetica Unmasked Uniform settings (10%/20% × nearest/stochastic), three additional Diginetica Unmasked Recency settings (10%-nearest, 10%-stochastic, 20%-stochastic), and Masked Recency Substitution 20%-nearest on both datasets. Two older CPU/GPU verification records are kept separate, not counted as independent seeds.

The conclusion distinguishes the repeatable small RetailRocket Recall gain from MRR or relative robustness. It does not claim a universal SSL gain, recency-over-uniform advantage, or statistical significance.

## Build locally

With a TeX distribution providing the standard packages:

```bash
cd final-report
latexmk -pdf main.tex
```

For table regeneration only (standard-library Python):

```bash
python3 final-report/build_latex_tables.py
```

For re-auditing committed JSON and rebuilding numerical exports/figures, from the repository root using existing NumPy/Matplotlib dependencies:

```bash
.venv/bin/python final-report/build_report.py
python3 final-report/build_latex_tables.py
```

`build_report.py` also regenerates the older Markdown/HTML companion; it does not rewrite the LaTeX prose. Its source is pinned to `6da0dc81166ecd145df55c0e3c91dc3b1f0fad3b` (`experiment/baseline-aligned-multiseed`), including SSL study `caaf9eb`. Revised-poster reference: `1d96cd0` on `poster`. It reads Git objects without switching branches or downloading private data. Missing training-commit metadata in 52/69 records remains explicit.

## Numerical supplement

| File | Contents |
|---|---|
| `run-inventory.csv` | All 69 runs, settings, selected epochs, costs and provenance. |
| `all-condition-results.csv` | 690 canonical clean/noisy evaluations, each with six metrics. |
| `primary-summary.csv` | Twelve dataset/model five-seed summaries. |
| `paired-effects.csv` | Matching-seed intervention differences and masking/policy comparisons. |
| `condition-summary.csv` | Each primary model's clean and nine corrupted conditions. |
| `supporting-ablations.csv` | All nine additional single-seed configurations. |
| `historical-records.csv` | Older CPU/GPU verification, excluded from seed aggregation. |
| `training-history.csv` | Recorded losses, validation scores, durations and diagnostics. |
| `run-configurations.json` | Full available settings, software and artifact metadata. |
| `stratified-length-results.csv` | Eighteen seed-2028 baseline/control prefix-length evaluations. |
| `source-records.json` | Source hashes, input identities and audit scope. |

Scores are multiplied by 100; noisy summaries average the nine corruptions within a run. Standard deviations are sample standard deviations across training seeds, not confidence intervals.

## Submission reminder (course instructions supplied by the team)

Aim for 8–10 main-text pages, excluding references/appendices; include references and the one-page team-agreed contribution statement. One teammate submits one PDF on Gradescope by **December 7, 11:59 PM Pacific**, adding every teammate to the submission. Each member must separately submit the required peer evaluation. The team should compile and review the completed LaTeX source before submitting.
