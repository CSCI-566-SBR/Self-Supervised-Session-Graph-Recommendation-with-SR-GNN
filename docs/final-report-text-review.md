# Final report: proposed changes to visible text

This document covers only text rendered in `final-report/main.pdf`. It excludes LaTeX comments, the README, build scripts, and unused drafts. All 21 items have been applied to the LaTeX source. Page numbers refer to the reviewed 18-page PDF and may change after editing.

## Re-check of the revised report — December 6, 2026

**Verdict:** The previously identified visible report-generation commentary and unexplained proposal/internal-note references have been removed or rewritten. The revised text reads as a standalone report. Poster and midterm mentions remain in individual contribution descriptions, where they describe actual project work and are appropriate.

**Verification:** Re-read the section sources, contribution statement, appendices, and source changes; checked the compiled PDF text. All 13 table files and 11 CSV/JSON exports are byte-identical to the previously verified versions. The current PDF has 18 pages, main text ends on page 10, and contributions occupy page 12. The current compilation log reports no errors, warnings, or overfull boxes. This re-check does not independently rerun training or verify public accessibility of the external supplement links.

The completed items below are retained as the review history.

## 1. Related Work — Reproduction and adaptation

**Status:** Completed.

**File:** `final-report/sections/02-related-work.tex`, line 9

**Original text:**

> One-based item indexing already appears in the reference preprocessing and is not our novelty.

**Suggested replacement:**

> We retain the reference preprocessing’s one-based item indexing.

**Reason:** States the methodological fact without unnecessary defensive framing.

## 2. Models and SSL Extension — SR-GNN readout

**Status:** Completed.

**File:** `final-report/sections/04-method.tex`, line 11; PDF page 4

**Original text:**

> The inspected readout has no explicit softmax over positions.

**Suggested replacement:**

> The readout does not apply softmax normalization over positions.

**Reason:** Describes the model directly instead of narrating code inspection.

## 3. Experimental Design — Supporting runs

**Status:** Completed.

**File:** `final-report/sections/05-experiments.tex`, line 5; PDF page 5

**Original text:**

> Uniform node dropout exists in a utility, but no completed canonical node-dropout result is present; we make no outcome claim for it.

**Suggested change:** Delete this sentence. Retain the preceding list of evaluated configurations.

**Reason:** Unused utilities are irrelevant to the reported experimental study.

## 4. Experimental Design — Training and model selection

**Status:** Completed.

**File:** `final-report/sections/05-experiments.tex`, line 14

**Current text:**

> No test-based checkpoint selection is performed by the runner.

**Suggested replacement:**

> Checkpoints are selected exclusively using validation MRR@20.

**Reason:** States the experimental protocol without referring to an internal runner.

## 5. Experimental Design — Metrics and uncertainty

**Status:** Completed.

**File:** `final-report/sections/05-experiments.tex`, line 27

**Current text:**

> We report all agreed seeds and do not claim formal statistical significance or equivalence.

**Suggested replacement:**

> We report all five seeds; no formal significance or equivalence tests were performed.

**Reason:** Removes the unexplained reference to an agreement while preserving the statistical limitation.

## 6. Experimental Design — Source audit

**Status:** Completed.

**File:** `final-report/sections/05-experiments.tex`, lines 29–30; PDF page 6

**Original heading:** Source audit.

**Original text:**

> The report tables are generated directly from committed JSON results. The audit verifies 69 clean/robustness result pairs, 690 canonical run/condition observations, and shared recorded test hashes within every dataset/condition. It distinguishes deliberately modified DA training files and checks clean scores against their matching training results. No private-data preprocessing or GPU experiment is rerun to create this report.

**Suggested heading:** Data consistency.

**Suggested replacement:**

> The evaluation includes 69 completed runs and 690 clean or corrupted evaluations. Recorded test-data hashes and example counts agree across models within each dataset and condition. SR-GNN-DA uses training prefixes perturbed offline and saved as a fixed dataset before training. Reusing this dataset keeps perturbations consistent across runs and avoids repeated data-preparation overhead during training. The clean validation and test data are shared with the other models.

**Reason:** Retains relevant experimental controls and removes report-generation commentary.

## 7. Primary Five-Seed Results — Relative robustness

**Status:** Completed.

**File:** `final-report/sections/06-results.tex`, line 32; PDF page 7

**Original text:**

> An earlier single-seed retention improvement did not persist as a general five-seed advantage. Complete relative drops, corruption-specific summaries, and secondary NDCG/cutoff-10 results are retained in the appendices and numerical exports rather than omitted when they do not favor SSL.

**Suggested replacement:**

> The appendices and numerical supplement provide complete relative degradation results, corruption-specific summaries, and secondary NDCG and cutoff-10 metrics.

**Reason:** Removes an unidentified earlier result and commentary about the authors’ reporting choices. Retain the preceding sentence with the measured Diginetica degradation values.

## 8. Supporting Ablations — Item substitution

**Status:** Completed.

**File:** `final-report/sections/07-ablations.tex`, line 23; PDF page 8

**Original text:**

> The proposal’s optional semantic-substitution goal was not implemented by these random-ID replacements.

**Suggested replacement:**

> These substitutions use random item identities; semantic substitution based on product metadata was not evaluated.

**Reason:** Defines the scope without requiring readers to know the proposal.

## 9. Supporting Ablations — Broader-study conclusion

**Status:** Completed.

**File:** `final-report/sections/07-ablations.tex`, line 26

**Original text:**

> Their negative/mixed outcomes support retaining the complete study rather than reporting only the primary configuration’s favorable RetailRocket Recall result.

**Suggested change:** Delete this sentence. Retain the preceding sentences describing the tested settings and their mixed results.

**Reason:** The report should state the findings directly, without discussing whether unfavorable experiments were included.

## 10. Discussion and Limitations — Computation and provenance

**Status:** Completed.

**File:** `final-report/sections/08-discussion.tex`, line 10; PDF page 9

**Original text:**

> The aligned baseline notes identify Tesla P100 GPUs with PyTorch 2.4.1+cu121. JSON records report CUDA but do not consistently identify GPU model names. Training commit metadata is absent in 52 of 69 canonical records, across multiple seeds. The pinned source identifies the reviewed repository snapshot, not a verified training commit for every recorded run. Settings, artifact identities, and available provenance are retained rather than filling missing fields with inferred values.

**Suggested replacement:**

> GPU availability on USC CARC varied across runs, so we could not guarantee identical hardware conditions for all experiments. The reported training times and memory measurements therefore describe the observed computational costs rather than a controlled comparison of model efficiency.

**Reason:** Explains the hardware limitation in plain language. Detailed training-provenance limitations remain in the appendix.

## 11. Discussion and Limitations — Limits of generalization

**Status:** Completed.

**File:** `final-report/sections/08-discussion.tex`, line 13

**Original text:**

> Completed result files also do not provide a complete inventory of failed or aborted compute attempts.

**Suggested replacement:**

> Reported computational costs cover completed runs and exclude failed or aborted attempts.

**Reason:** States the practical limitation directly.

## 12. Team Contribution Statement — Submission reminder

**Status:** Completed.

**File:** `final-report/contributions.tex`, line 35; PDF page 12

**Original text:**

> The contribution statement accompanies the team report. Each member must also complete the separate required peer evaluation after report submission, following the course instructions.

**Suggested change:** Delete this paragraph.

**Reason:** This is an administrative instruction, not report content. Retain the contribution descriptions, agreement statement, and date. References to actual poster or midterm work in individual contributions are appropriate and need not be removed.

## 13. Appendix B — Corruption Conditions and Prefix Length

**Status:** Completed.

**File:** `final-report/appendices.tex`, line 16

**Original text:**

> No SSL length-stratified records were present in the reviewed inventory.

**Suggested replacement:**

> Length-stratified evaluation was conducted during the baseline study for SR-GNN, SR-GNN-DA, and SASRec (Table~\ref{tab:length-stratified}). For SSL, we prioritized five-seed comparisons of overall accuracy and noise robustness because the observed effects were small and required repeated evaluation. Whether SSL benefits particular prefix-length groups remains an open question.

**Reason:** Explains the baseline diagnostic and subsequent prioritization of repeated-seed SSL evaluation, links to the length-stratified results table, and acknowledges that length-specific SSL effects remain unevaluated.

## 14. Appendix D — Computation and Historical Verification

**Status:** Completed.

**File:** `final-report/appendices.tex`, line 55

**Original text:**

> The historical files are results_cpu.json and results_gpu.json under the Diginetica SR-GNN seed-2028 directory. Their full available provenance is retained in historical-records.csv. The canonical seed-2028 result has its own runtime; older timings are not substituted into its record. The supplement preserves epoch histories, validation scores, selected epochs, software, and individual memory/cost fields. Failed or unrecorded compute attempts are not reconstructed.

**Suggested replacement:**

> The historical CPU/GPU verification runs are excluded from independent-seed counts and primary runtime summaries. The numerical supplement provides their available provenance, together with epoch histories, validation scores, selected epochs, software versions, and per-run memory and timing measurements. Computational costs cover completed runs only.

**Reason:** Preserves interpretation of the historical results while removing internal directory navigation and reconstruction commentary.

## 15. Appendix E — Title and repository snapshots

**Status:** Completed.

**File:** `final-report/appendices.tex`, lines 57–59; PDF page 18

**Original title:** Source Provenance and Reproduction Scope

**Suggested title:** Reproducibility and Supplementary Materials

**Original text:**

> The reviewed research tree is 6da0dc81166ecd145df55c0e3c91dc3b1f0fad3b on experiment/baseline-aligned-multiseed, including the completed SSL study at caaf9eb2595c179f7814e38f9707df1a8c6ce404. These snapshots were inspected December 1, 2026. The proposal, midterm report/source, final implementation, and recorded experiments informed this report.

**Suggested replacement:**

> The project repository contains the implementation, experiment configurations, results, and supplementary materials: https://github.com/CSCI-566-SBR/Self-Supervised-Session-Graph-Recommendation-with-SR-GNN.

**Reason:** Provides a single repository link without source commit hashes, branch names, inspection dates, or unexplained prior-document references.

## 16. Appendix E — Frozen artifacts

**Status:** Completed.

**File:** `final-report/appendices.tex`, line 61; PDF page 18

**Original text:**

> Hugging Face distributes frozen artifacts; it does not train the recommender in this experiment.

**Suggested replacement:**

> Frozen processed datasets for Diginetica and RetailRocket, including deletion-augmented training data, are hosted by the CSCI-566-SB organization on Hugging Face: https://huggingface.co/CSCI-566-SB. Dataset revisions and SHA-256 checksums are recorded in the experiment configurations and results in the project repository. Access to the private datasets requires permission.

**Reason:** Provides the Hugging Face link and explains where exact versions and checksums can be found, without listing long revision hashes in the report. Retains the private-data access restriction.

## 17. Appendix E — Audit scope

**Status:** Completed.

**Follow-up:** Item 20 contains the final simplified wording for this passage.

**File:** `final-report/appendices.tex`, line 63; PDF page 18

**Original heading:** Audit scope.

**Original text:**

> The reporting script reads committed JSON through Git objects without switching branches, downloading data, or training models. It checks the 60+9 inventory, supporting settings, shared recorded test hashes/population sizes, clean-score agreement, finite metrics, cutoff ordering, and DA’s different training bytes. Source-record hashes identify reviewed JSON files; per-run input hashes identify recorded data artifacts. These are consistency checks on stored evidence, not independent reproduction of GPU runs or direct re-hashing of unavailable private inputs.

**Suggested heading:** Consistency checks.

**Suggested replacement:**

> Consistency checks cover the 60 primary and nine supporting runs, their configurations, shared recorded test-data hashes and population sizes, agreement between clean evaluations, finite metric values, and metric ordering across cutoffs. Result-file hashes identify the archived experimental records, while per-run input hashes identify the recorded data artifacts. These checks establish consistency of the recorded evidence; they do not independently reproduce training or validate the private input data.

**Reason:** Preserves the checks and their limits while removing narration of the report-generation workflow.

## 18. Appendix E — Training provenance

**Status:** Completed.

**Follow-up:** Item 20 contains the final simplified wording for this passage.

**File:** `final-report/appendices.tex`, line 65; PDF page 18

**Original text:**

> Available training and evaluation commits and checkpoint hashes remain separate; the reviewed source commit does not fill missing training commits.

**Suggested replacement:**

> Available training commits, evaluation commits, and checkpoint hashes are reported separately. The current repository version does not establish the exact training version for runs with missing metadata.

**Reason:** Preserves an important provenance distinction without inspection-oriented language. Retain the surrounding statements about missing metadata and nondeterministic GPU execution.

## 19. Appendix E — Numerical supplement

**Status:** Completed.

**File:** `final-report/appendices.tex`, line 67; PDF page 18

**Original text:**

> run-inventory.csv enumerates all trainings; all-condition-results.csv contains 690 clean/noisy rows with six ranking metrics each. primary-summary.csv, condition-summary.csv, and paired-effects.csv preserve repeated-seed summaries. supporting-ablations.csv, training-history.csv, run-configurations.json, historical-records.csv, and stratified-length-results.csv retain supporting evidence. source-records.json records source identities. build_report.py produces the audited exports/figures, and build_latex_tables.py renders the included editable LaTeX tables. Neither reporting step trains models.

**Suggested replacement:**

> The numerical supplement contains the complete 69-run inventory and 690 clean or corrupted evaluations, each with six ranking metrics. It also provides repeated-seed summaries, paired effects, supporting ablations, training histories, run configurations, historical verification results, length-stratified evaluations, and available provenance. These materials are available in the `final-report` directory of the project repository linked above.

**Reason:** Describes what readers can obtain without discussing how the report was generated. Provide an accessible supplement link or bundle the supplement with the submission. If neither is possible, revise references to the supplement to identify what is actually available.

## 20. Appendix E — Concise reproducibility statement

**Status:** Completed.

**File:** `final-report/appendices.tex`, paragraphs following the frozen-artifact description.

**Original heading:** Consistency checks.

**Original text:**

> Consistency checks cover the 60 primary and nine supporting runs, their configurations, shared recorded test-data hashes and population sizes, agreement between clean evaluations, finite metric values, and metric ordering across cutoffs. Result-file hashes identify the archived experimental records, while per-run input hashes identify the recorded data artifacts. These checks establish consistency of the recorded evidence; they do not independently reproduce training or validate the private input data.
>
> Training commit metadata is missing in 52 of 69 canonical records. Available training commits, evaluation commits, and checkpoint hashes are reported separately. The current repository version does not establish the exact training version for runs with missing metadata. Forced deterministic GPU algorithms are disabled. Matched seed numbers therefore do not imply bit-identical computation or synchronized random operations across architectures.

**Replacement heading:** Experimental reproducibility.

**Replacement text:**

> Across all 69 runs, test-data checksums and example counts were checked for consistency between models, and clean-test scores were cross-checked between standard and robustness evaluations. Run configurations, dataset checksums, and available code-version and checkpoint information are provided in the numerical supplement.
>
> The exact training code version was not recorded for 52 runs, limiting their exact reproduction. Random seeds were fixed for each run, but deterministic GPU execution was not enforced; repeated training can therefore produce different results.

**Reason:** Combines and simplifies items 17 and 18, removes repetitive audit terminology, and retains the relevant reproducibility checks and limitations.

## 21. Task, Data, and Perturbations — Dataset-version reference

**Status:** Completed.

**File:** `final-report/sections/03-data.tex`, line 18.

**Original text:**

> Exact artifact revisions and provenance are provided in Appendix~\ref{app:provenance} and the machine-readable supplement.

**Replacement text:**

> Dataset versions and checksums are documented in the project repository, linked in Appendix~\ref{app:provenance}.

**Reason:** Corrects the reference after Appendix E was simplified to provide repository and dataset links rather than listing exact artifact revisions.

## Content to preserve

- Experimental numbers, tables, figures, equations, and reported findings.
- The limitations concerning filtering before temporal splitting, target-aware corruption, single-seed ablations, masking’s confounded effects, missing hardware metadata, and the absence of significance tests.
- Implementation details that explain the evaluated method, including binary adjacency, one-way InfoNCE, masking behavior, and protected transitions.
- Individual contribution descriptions, including actual poster and midterm work.

After applying the changes, recompile the report and check pagination, references, and table placement. The edits should change presentation, not the experimental evidence.
