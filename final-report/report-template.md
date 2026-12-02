# Self-Supervised Session-Graph Recommendation with SR-GNN

## Final report: complete repeated-seed study and supporting ablations

**Alekhya Nadimpalli · Bhaskar Mahajan · Rylan Lewis · Shwetha Sadanand · Yash Jain**

Department of Computer Science, University of Southern California · CSCI-566

December 1, 2026

**Evidence coverage:** 69 canonical completed training runs: 60 primary model–dataset–seed combinations and nine seed-2028 supporting ablations. Every canonical run has clean evaluation and nine fixed corruption evaluations. Two historical CPU/GPU verification records are documented separately.

## Abstract

Session-based recommendation predicts the next item from an anonymous observed click sequence. We reproduce an SR-GNN backbone, implement a session-adapted SASRec reference and a deletion-augmented SR-GNN control, and investigate whether contrastive training with uniform or recency-aware graph perturbations improves accuracy or noise robustness. The primary study evaluates six models on Diginetica and RetailRocket using seeds 2024–2028, with identical evaluation artifacts and fixed deletion, substitution, and mixed corruptions at 5%, 10%, and 20%. Nine additional seed-2028 runs examine unmasked uniform SSL, 10% versus 20% budgets, nearest versus stochastic rounding, and masked recency-aware item substitution. SASRec leads the primary accuracy comparison. Unmasked Recency improves RetailRocket Recall@20 by 0.196 percentage points (pp) on clean data and 0.203 pp averaged across corruptions, with positive paired differences in all five seeds; mean MRR does not improve. Identical-pair masking recovers much of the Diginetica unmasked-SSL deficit but does not establish superiority over plain SR-GNN. The simpler deletion-augmentation control gives slightly larger RetailRocket Recall gains. Supporting ablations do not establish a consistent accuracy or robustness advantage. The evidence supports small, dataset- and metric-dependent effects, rather than a general SSL or recency-over-uniform improvement.

## 1. Introduction and research questions

Anonymous browsing sessions offer limited evidence of intent. Missing events remove context; unrelated events may supply misleading context. Graph-based session recommenders explicitly encode observed item transitions, making graph augmentation a natural intervention, but that motivation does not guarantee a benefit from auxiliary self-supervision.

Our project makes a focused extension to an established encoder rather than proposing a new graph architecture. It separates three questions:

1. **RQ1 — reference-model performance:** How does SR-GNN compare with a session-adapted SASRec under a common task, catalog, chronological split, and ranking protocol?
2. **RQ2 — noise sensitivity:** How do deletion, substitution, and mixed clickstream corruptions affect recommendation, and how does degradation change with severity?
3. **RQ3 — contrastive intervention:** Does graph-view SSL help the SR-GNN backbone, does identical-pair masking change its effect, and does recency weighting outperform uniform selection under a matched deletion budget?

The contributions are a versioned data/perturbation contract; a shared-encoder SSL implementation with protected, budget-matched views; a six-model, two-dataset, five-seed comparison; and a broader single-seed study that reports unsuccessful as well as favorable outcomes. All reported numerical findings below are recomputed from committed records. This report does not retrain the models.

## 2. Related work and relationship to the original baselines

[SR-GNN](https://arxiv.org/abs/1811.00855) models a session as a directed item graph and combines gated propagation with local/global readout [1]. [SASRec](https://arxiv.org/abs/1808.09781) uses causal sequence self-attention [2]. They supply the two architectural references, not new architectures introduced by this project.

[Self-supervised Graph Learning (SGL)](https://arxiv.org/abs/2010.10783) contrasts augmented representations on user–item graphs with a LightGCN backbone [3]. Our contrastive units are whole session representations encoded by SR-GNN. [DHCN](https://arxiv.org/abs/2012.06852) already uses self-supervision for session recommendation through hypergraph and line-graph channels [4]; we do not implement those channels. [Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) provides the InfoNCE objective family [5], while our positive pairs are augmented views of the same prefix. These precedents constrain the novelty claim: the contribution is a controlled augmentation/masking study, not the invention of self-supervised session recommendation.

### 2.1 Reproduction versus adaptation

| Component | Retained | Changed or qualified in this project |
|---|---|---|
| SR-GNN | Released directed-graph backbone, gated propagation, last-item and attention readout, catalog scoring. | Recursive filtering, frozen artifacts, chronological validation, single validation-selected checkpoint, repeated seeds, and added augmentation/SSL evaluation. |
| SASRec | Item/position embeddings, causal self-attention, feed-forward blocks, last-position representation and tied item scoring. | Session-prefix/one-target formulation; full-catalog multiclass cross-entropy and ranking in place of the original sampled-negative training/evaluation; project training schedule and settings. |
| SR-GNN-DA | Same SR-GNN architecture and recommendation objective. | A project control trained on a fixed, partially deleted training artifact, with no contrastive objective. |

The released SR-GNN preprocessing also uses one-based real item IDs; that convention is not a new contribution. Its released session batching uses binary repeated edges, which our implementation follows, although the paper describes occurrence-based edge weighting. The original repository offers a random validation helper; our experiments use explicit chronological validation and choose checkpoints by validation MRR@20 [6–8].

The original SR-GNN paper reports Diginetica P@20 of 50.73 and MRR@20 of 17.59. Our five-seed SR-GNN means are 49.575 Recall@20 and 17.118 MRR@20 under a different processed population and checkpoint protocol. These differences are not an exact matched-data replication, and we did not isolate a causal explanation for the gap. The original paper's P@20 naming should not be confused with the general precision@K formula.

## 3. Data preparation and reproducibility

### 3.1 Sources and processed examples

Diginetica uses `train-item-views.csv` with supplied session IDs, event dates, and timeframe offsets where available. RetailRocket uses `events.csv`, retains only item-view events, and starts a new visitor session after more than 30 minutes of inactivity. Persistent visitor profiles and product metadata are not model features.

We recursively remove sessions shorter than two clicks and items with fewer than five occurrences until the retained event set stabilizes. Whole sessions are assigned to train, validation, or test by their final timestamp. Diginetica uses seven-day validation and test windows; RetailRocket uses fourteen-day windows. A training-only, contiguous vocabulary maps real items to IDs 1…N; zero is reserved for padding. Unknown validation/test events are removed, and sessions that become too short are discarded.

Within each split, a session `[A,B,C,D]` expands to `[A]→B`, `[A,B]→C`, and `[A,B,C]→D`. Thus counts below refer to prefix/target examples, not unique original sessions. One-click prefixes remain valid even though complete retained sessions contain at least two clicks. A past occurrence of the target item identity is legitimate observed context; the withheld future event is not an input feature.

{{DATA_TABLE}}

### 3.2 Frozen artifacts and Hugging Face distribution

Each model-ready condition contains `train.txt`, `validation.txt`, `test.txt`, `item_mapping.pkl`, and `preprocessing_summary.json`. Despite their extension, split files are trusted binary pickles. The shared loader validates file structure, IDs, mapping ranges, and reported catalog size. Pipeline summaries/logs record source schema, filtering counts, time cutoffs, and unknown-event handling.

Private Hugging Face dataset repositories distribute the frozen clean/noisy artifacts. Revision pins and SHA-256 checksums identify the exact bytes used. Noise directories reuse clean training, validation, and vocabulary files and replace only evaluation prefixes. SR-GNN-DA intentionally has different training bytes; it retains shared validation/test/mapping identities. Matching hashes establish artifact identity, not correctness of every methodological choice.

The reviewed records use the following clean snapshots:

{{ARTIFACT_TABLE}}

DA artifacts use Diginetica revision `6880055050e244ecff139131cdaa711abd6230f7` and RetailRocket revision `31642172499494a34051774ad427f6d4a74e71a1`. Per-run revisions and checksums are exported in `run-inventory.csv` and `source-records.json`. Raw events and trained checkpoints were not downloaded for this report; raw-source hashes and detailed filtering counts reside in the pinned data summaries rather than being reconstructed here.

### 3.3 Temporal and population qualifications

Frequency filtering is performed before the temporal split and therefore uses global frequency information. Session-end assignment also keeps a boundary-spanning session together. The protocol protects held-out events, uses a training-only catalog, and separates validation from testing, but is not a fully causal event-by-event production replay. Removing unknown future items makes this a closed-catalog study; it does not test new-item cold start.

## 4. Models and training objectives

### 4.1 SR-GNN

For each observed prefix, unique item IDs form nodes and consecutive occurrences define directed transitions. Repeated transitions become binary adjacency entries. Incoming and outgoing adjacency are normalized separately. Aliases map sequence positions to graph nodes, preserving repeated-item positions for readout.

Item embeddings have dimension 100. One gated message-passing step aggregates transformed incoming and outgoing neighbor information. The session representation combines the final observed item's hidden vector with an attention-weighted sum over observed positions, then applies a hybrid linear projection. The inspected readout does not softmax-normalize attention across positions. This session readout is distinct from a Graph Attention Network's neighbor-attention layer.

Candidate logits are dot products with the shared item embedding table, excluding padding. Recommendation loss is full-catalog cross-entropy against the separate next-item label. The model has 4,358,300 parameters on Diginetica and 4,748,200 on RetailRocket.

### 4.2 Session-adapted SASRec

SASRec receives left-padded ordered prefixes, combines scaled item embeddings with learned positions, applies two pre-normalized causal self-attention/feed-forward blocks, and uses the final position to score catalog items. The reported settings are hidden dimension 100, one attention head, maximum sequence length 50, and dropout 0.2. Longer prefixes retain the latest 50 items. Padding positions are masked and their representations zeroed.

The baseline shares prefix examples, catalog, recommendation-loss family, and ranking implementation with SR-GNN. It differs from the original paper's user-history/per-position sampled-negative formulation and sampled-candidate evaluation [2,9]. The comparison is controlled under our task, not an exact reproduction of SASRec's original scores or an exhaustive architecture-specific hyperparameter search. Parameter counts are 4,334,100 and 4,724,000 on the two datasets.

### 4.3 SR-GNN-DA

The deletion-augmented control selects 50% of training examples using seed 2026 and requests deletion of 10% of pooled observed clicks within the selected subset, approximately 5% of all training clicks. It uses the same SR-GNN architecture and ordinary recommendation loss on a fixed modified training artifact. Targets, validation, and testing remain unchanged. DA differs from online graph-edge SSL in edit strength, representation, and objective; it is a useful simpler control, not a perfectly matched objective-only ablation.

### 4.4 Shared-encoder SSL: clean recommendation, augmented contrast

The SSL wrapper has one encoder parameter set and no extra learned projection head. Clean graphs produce recommendation logits for every training example. Two augmented graph inputs produce session embeddings for an auxiliary contrastive task. Concatenating the three graph batches into one encoder call is an efficiency optimization; outputs are separated before computing the losses.

```text
Clean observed prefix ─┬─ clean graph ─────────→ shared SR-GNN → recommendation loss
                      └─ augmented view 1/2 ──→ same encoder → optional pair mask → InfoNCE

L_total = L_rec + λ L_ssl, with λ = 0.01
```

InfoNCE L2-normalizes view embeddings, forms first-view/second-view cosine logits divided by temperature τ=0.2, and applies cross-entropy so each first view identifies its matching second view. Other second-view examples in the eligible batch are negatives. It is a one-way objective, with gradients to both views, rather than an explicit mean of forward and reverse losses. SSL is trained jointly; ordinary evaluation uses the SR-GNN recommendation path and generates no augmented views. With λ=0, the wrapper reduces to recommendation training.

### 4.5 Budget-matched graph deletion

For a prefix of L clicks, let M=L−1 be the number of original transition occurrences. Prefixes with at most two clicks are unchanged. The nearest-rounded deletion count is:

```text
k = min(round(b M), M − 1),   b ∈ {0.10, 0.20}.
```

The final observed transition is ineligible for deletion. Uniform deletion samples k eligible occurrences without replacement with equal weights. Recency deletion uses the same count and protection but samples earlier transitions with larger weights:

```text
w_i = ((M − i)/(M − 1))^γ,   i = 1,…,M−1;   γ=2.
```

These are relative sampling weights, not independent per-edge probabilities. “Recency” refers to sequence position, not wall-clock age. Edge deletion retains the item sequence/nodes for readout and removes selected transition occurrences without creating shortcut edges. Because graph adjacency is binary, removing an occurrence of a repeated transition need not alter the model input.

Stochastic rounding uses floor(bM) plus a Bernoulli draw for the fractional remainder, then applies short-prefix/protection constraints. One edit-count draw is shared by the two views; position draws are separate. A dedicated count RNG keeps budget randomness separate from selection randomness. Protection can still make realized global edits lower than the nominal budget. Only the primary six-model study uses nearest rounding throughout; stochastic rounding is supporting evidence.

### 4.6 Masked recency-aware item substitution

The additional substitution variant samples earlier click positions with recency weights, protects the last observed click, and replaces selected identities using the training vocabulary, excluding the replaced ID and target. It uses the same protected/rounded count mechanism, then rebuilds node IDs, aliases, and adjacency separately for each view. It is random-vocabulary substitution, not the proposal's optional semantic/metadata-based nearest-neighbor substitution. Only masked 20%-nearest substitution was completed, once per dataset at seed 2028; no unmasked-substitution counterpart is available.

### 4.7 Identical-pair masking

Unmasked InfoNCE includes every paired example, even when its two actual graph inputs are identical. Masked InfoNCE retains only examples whose two views differ. For deletion it compares the binary transition inputs; for substitution it detects sequence changes determining the rebuilt inputs. The comparison is view 1 versus view 2, not either view versus clean, and is not a global duplicate-prefix or semantic false-negative detector.

If K of B pairs remain, both similarity-matrix axes are filtered and the loss is `(K/B) × InfoNCE_K`; for K<2 it is differentiable zero. Recommendation still uses all B clean examples. Consequently masking jointly changes example eligibility, the negative pool, and effective contrastive strength. A recovery after masking cannot be attributed uniquely to any one of those changes, and unchanged inputs alone do not establish learned representation collapse.

## 5. Experimental design

### 5.1 Primary repeated-seed comparison

{{MODEL_TABLE}}

Each row is evaluated on both datasets with seeds 2024–2028: 60 model–dataset–seed combinations. The seed controls initialization and data-loader randomness; the SSL augmentation seed setting remains 2026 and combines with worker streams. Forced deterministic GPU algorithms are disabled. Seeded inputs/training controls therefore do not imply cross-machine bit-identical GPU results.

### 5.2 Supporting experiments, explicitly included

{{SUPPORT_COVERAGE}}

These nine runs are all seed 2028 and are not extra independent replications of the primary means. For matched single-seed plots, the corresponding primary seed-2028 configurations supply additional reference points; they are not counted again. Uniform node dropout is implemented in an augmentation utility, but there is no canonical completed node-dropout run in the reviewed inventory, so no outcome is asserted for it.

### 5.3 Fixed corruption evaluation

Test corruption operates on observed click prefixes, not the SSL edge lists. The generator selects a pooled edit budget across examples using seed 2026. Deletion removes clicks; substitution replaces clicks with eligible training IDs; mixed noise selects the operation randomly and can substitute when deletion would violate the minimum-length rule. Each type is evaluated at 5%, 10%, and 20%: nine fixed noisy conditions plus clean.

Targets, example order, and population size remain fixed. One-click prefixes are unchanged and originally longer prefixes are not shortened below two. Test replacement excludes the target to avoid introducing the answer as synthetic evidence; this is a label-informed corruption constraint, not target input to the recommender. Unlike primary SSL views, evaluation corruption does not universally protect the final observed click.

### 5.4 Training and checkpoint selection

{{HYPERPARAMS}}

Validation MRR@20 selects one saved checkpoint. Training ends at the epoch cap or after ten stale epochs, restores the selected checkpoint, and evaluates clean/noisy tests. Adam uses fused execution on CUDA where supported. The records reflect a common comparison protocol rather than a demonstrated optimal setting for every architecture. No final test-based selection is performed by the training runner, but the study's development-time ablation selection was not a preregistered protocol.

### 5.5 Metrics, aggregation, and uncertainty

Full-catalog ranking reports Recall, MRR, and NDCG at K=10 and 20. A target with rank r contributes `1[r≤K]`, `1[r≤K]/r`, and `1[r≤K]/log2(r+1)` respectively. Scores in tables are multiplied by 100. The shared rank implementation breaks exact ties in favor of lower item ID and does not exclude all previously clicked items.

Within each seed, a noisy summary is the equally weighted average of nine noisy conditions. Then we calculate mean and sample standard deviation across five seeds. Relative degradation is `100(C−N)/C`, computed within seed before averaging; higher absolute accuracy does not imply lower relative degradation. Paired differences subtract methods at matching seed numbers. Mean ± sample std is descriptive run variability, not a confidence interval; no significance or equivalence test is claimed.

## 6. Primary five-seed results

![Figure 1. Plain SR-GNN noise sensitivity: relative Recall@20 decrease, mean ± sample standard deviation over five seeds.](figures/noise-sensitivity.svg)

### 6.1 Clean and mean-corrupted Recall/MRR

{{PRIMARY_TABLES}}

### 6.2 Reference architectures and the simple augmentation control

SASRec exceeds SR-GNN on clean and mean-corrupted Recall@20 and MRR@20 in all five paired seeds on both datasets. Clean Recall advantages are 2.634 pp on Diginetica and 2.769 pp on RetailRocket. Its higher absolute scores and lower measured relative degradation under this protocol support it as the strongest reference here, not a universal claim that self-attention is inherently immune to noisy interactions.

DA is below SR-GNN on Diginetica's mean metrics. On RetailRocket its Recall gains are +0.236 pp clean and +0.265 pp mean-corrupted, both positive in all five seeds, slightly larger than unmasked recency SSL's gains. DA's MRR changes are small and mixed across seeds. Improvements from this simpler control limit attribution of the RetailRocket gain specifically to contrastive learning.

### 6.3 SSL, masking recovery, and recency versus uniform

Unmasked Recency reduces Diginetica clean MRR by 0.323 pp and mean-corrupted MRR by 0.366 pp relative to SR-GNN. Masked Recency recovers 0.303 pp clean MRR and 0.319 pp mean-corrupted MRR relative to Unmasked Recency, in all five paired seeds. It still trails the backbone by approximately 0.020 pp clean MRR and 0.047 pp mean-corrupted MRR. Recovery is not superiority.

On RetailRocket, Unmasked Recency gains +0.196 pp clean and +0.203 pp mean-corrupted Recall in all five seeds. Clean and mean-corrupted MRR differences are approximately −0.002 and −0.006 pp. A target entering the top 20 near the cutoff can improve Recall without materially improving reciprocal rank; other rank movements may offset that small gain.

Masked Recency and Masked Uniform have small, mixed differences. The study does not establish a consistent recency advantage or prove practical equivalence. Figure 2 displays paired differences and sample variability instead of an unqualified winner label.

![Figure 2. Paired clean/noisy effects relative to SR-GNN; error bars are sample standard deviations of five paired differences, not confidence intervals.](figures/paired-effects.svg)

### 6.4 Relative degradation and corruption-specific patterns

{{NOISE_TABLE}}

At 20% corruption, SR-GNN's mean relative Recall loss is 17.716% under substitution versus 2.255% under deletion on Diginetica, approximately 7.9×. The corresponding RetailRocket losses are 11.100% and 1.190%. Substitution is consistently the most damaging tested condition. Adding incorrect identities/transitions is a plausible explanation, but the experiments do not isolate an internal attention or message-passing failure mechanism.

{{DEGRADATION_TABLE}}

On RetailRocket, Unmasked Recency's mean relative Recall drop is 3.989% versus 4.014% for SR-GNN, but the improvement occurs in only two of five paired seeds; its MRR drop is slightly worse. Thus the repeatable absolute corrupted-Recall gain is not a repeatable general robustness result. On Diginetica the earlier single-seed masked-Recall-retention advantage also does not persist as a general five-seed gain.

### 6.5 Additional ranking metrics

NDCG@20 is included to avoid restricting the report to favorable Recall outcomes. Full Recall/MRR/NDCG at both cutoffs, for every clean/noisy condition and every canonical run, are exported in `all-condition-results.csv`. Primary condition-level mean/std and mean-noisy metrics are in `condition-summary.csv` and `primary-summary.csv`.

{{NDCG_TABLE}}

## 7. Supporting seed-2028 ablations

The nine additional runs omitted from the original poster coverage are reported here in full. They share the evaluation population and fixed test conditions with the corresponding primary seed-2028 references. Their results are individual observations, not five-seed estimates.

### 7.1 Clean accuracy of all nine additional runs

{{SUPPORT_CLEAN}}

### 7.2 Mean-corrupted accuracy and relative degradation

{{SUPPORT_NOISY}}

### 7.3 Unmasked uniform deletion: four runs

Diginetica Uniform SSL was trained at 10% and 20%, each with nearest and stochastic rounding. All four have lower clean and mean-corrupted MRR than the matched plain SR-GNN reference. Across all eight unmasked Uniform/Recency budget/rounding configurations, clean MRR ranges from approximately 16.765 to 16.835 versus 17.100 for SR-GNN. Merely changing the budget or rounding rule did not remove the observed MRR deficit.

### 7.4 Additional recency settings: three runs

The additional Diginetica Recency settings are 10%-nearest, 10%-stochastic, and 20%-stochastic; 20%-nearest is already in the primary study. Uniform and recency show small, metric-dependent trade-offs at this seed rather than a consistent recency ranking. Figure 3 presents all eight unmasked deletion settings, including the primary seed-2028 recency reference, without implying repeated-seed support for the seven additional deletion runs.

![Figure 3. Seed-2028 Diginetica budget/rounding ablation. Each point is one run; dashed horizontal lines mark plain SR-GNN. No uncertainty estimate is implied.](figures/supporting-budget-rounding.svg)

### 7.5 Masked recency substitution: two runs

Substitution SSL has clean Diginetica Recall/MRR of 49.370/17.085 and mean-corrupted Recall/MRR of approximately 46.146/15.830. These are below the seed-2028 SR-GNN values. RetailRocket clean Recall is 56.236 versus 56.231 for SR-GNN and mean-corrupted Recall is approximately 54.005 versus 53.958, but MRR/NDCG do not consistently improve.

Exposure to random-vocabulary substitutions in the auxiliary objective therefore did not establish a general substitution-resilience advantage. There is no unmasked-substitution counterpart, no five-seed substitution replication, and no semantic metadata model. Masked substitution cannot be counted as a third independent demonstration of the effect of masking.

### 7.6 Realized edit rates and identical views

{{DIAGNOSTICS}}

For Diginetica recency deletion with 20%-nearest, approximately 58.15% of prefixes receive zero deletions and only 25.36% of paired graph inputs differ in the first epoch of seed 2028. Identical graphs can additionally arise from repeated binary transitions or matching position draws. Stochastic rounding changes edit realization, especially at 10%, but does not automatically create more distinct pairs at every setting or recover accuracy. These are setting-specific diagnostics, not universal rates for all SSL training.

**Additional-ablation summary:** Single-seed ablations also tested unmasked uniform deletion, alternative deletion budgets and rounding rules, and recency-aware item substitution. These did not establish a consistent accuracy or robustness advantage. The complete supporting study is included here rather than omitted because it is absent from a poster chart.

## 8. Computational cost and implementation provenance

![Figure 4. Recorded training-plus-validation seconds per epoch, averaged across the five runs of each primary configuration. Error bars describe between-run variation of those epoch averages. These are not controlled hardware-normalized latency benchmarks.](figures/recorded-training-cost.svg)

{{COST_TABLE}}

SSL adds two view encodings and a batch-similarity objective without adding a new learned encoder at inference. Runtime is not necessarily three times the baseline because batching, graph construction, validation, and device utilization differ. The epoch timer includes validation; total runtime includes the recorded training/final evaluation procedure but not necessarily preprocessing, artifact download, or all later corruption evaluation. The inventory also includes recorded clean-evaluation duration and examples/second where available; those measurements include data loading and ranking metrics and are not pure neural-forward latency. Peak GPU allocation includes the run's measured training/evaluation memory and is not a production serving-memory guarantee.

The new aligned baseline records are documented as Tesla P100 runs with PyTorch 2.4.1+cu121, from commit `caaf9eb`. JSONs identify CUDA but do not all record a GPU model name. Python patch versions differ across some records. Training commit metadata is missing in 52 of the 69 canonical records, including multiple seeds; the pinned report source identifies the reviewed repository snapshot, not a verified training commit for every run. All canonical runtime/provenance fields, selected epochs, parameter counts, software versions, and artifact identities are exported individually. Timing comparisons should be treated as recorded engineering observations, not a controlled hardware study.

## 9. Discussion, limitations, and future work

**Interpretation of the hypothesis.** The primary positive SSL finding is a small RetailRocket Recall gain. The strongest diagnostic finding is Diginetica masking recovery relative to unmasked SSL. Neither establishes general accuracy, MRR, or noise-robustness superiority. Uniform/recency differences are small and mixed, while DA is competitive and SASRec is stronger.

**Identifiability.** Masking changes eligible examples, negatives, and loss scale simultaneously. DA also differs from online SSL in augmentation form and strength. Dataset differences in prefix length, item frequency, graph topology, and view diversity are plausible explanations, not isolated causal findings. We did not demonstrate representation collapse or a specific poisoned-attention mechanism.

**Statistical limits.** The six primary models have five seeds; the additional nine configurations have one. Corruption conditions are not independent training replications. No formal significance/equivalence tests or multiple-comparison corrections are claimed. Consistent paired directions are descriptive evidence, not a guarantee across other datasets or arbitrary training settings.

**Evaluation limits.** The catalog is training-defined, unknown future items are removed, and pre-split frequency filtering uses global event counts. Noise is synthetic, randomly generated under a fixed protocol and safeguards, with target-aware replacement exclusions. It does not establish production behavior under real accidental clicks, bots, changing popularity, or adaptive adversarial attacks.

**Tuning and cost limits.** The study is not an exhaustive search over λ, temperature, masking strength, or final-item protection. No complete failed/aborted-job inventory is available in the reviewed records; the reported census covers completed canonical artifacts, not every attempted compute job. Protecting the latest transition may itself retain noise when the latest click is accidental. Additional training computation was not accompanied by a broad accuracy advantage. No production recommendation service or real-time latency claim is evaluated.

Future work should quantify view diversity by prefix length and repetition, separately control masking's negative pool and loss scale, validate alternative augmentation policies and SSL settings systematically, test realistic noise, and use paired uncertainty analysis with a predeclared comparison plan. Semantic item substitution remains a distinct possible extension requiring reliable product features, not a completed result in this report.

## 10. Conclusion

A controlled two-dataset study of 69 canonical runs finds a strong asymmetry between missing and substituted clicks, a clear SASRec reference advantage, and mixed effects from SR-GNN self-supervision. Recency-aware SSL yields a small, repeatable RetailRocket Recall improvement; identical-pair masking recovers much of the Diginetica unmasked deficit. However, the simpler deletion control is competitive, Diginetica does not improve overall, mean MRR gains do not generalize, and recency does not consistently outperform budget-matched uniform deletion. The nine additional budget, rounding, uniform, and substitution ablations reinforce the need for cautious, complete reporting rather than establishing a general SSL win.

## References

1. Wu, S., et al. **Session-based Recommendation with Graph Neural Networks.** AAAI, 2019. [Paper](https://arxiv.org/abs/1811.00855).
2. Kang, W.-C., and McAuley, J. **Self-Attentive Sequential Recommendation.** ICDM, 2018. [Paper](https://arxiv.org/abs/1808.09781).
3. Wu, J., et al. **Self-supervised Graph Learning for Recommendation.** SIGIR, 2021. [Paper](https://arxiv.org/abs/2010.10783).
4. Xia, X., et al. **Self-Supervised Hypergraph Convolutional Networks for Session-based Recommendation.** AAAI, 2021. [Paper](https://arxiv.org/abs/2012.06852).
5. van den Oord, A., Li, Y., and Vinyals, O. **Representation Learning with Contrastive Predictive Coding.** 2018. [Paper](https://arxiv.org/abs/1807.03748).
6. CRIPAC-DIG. **Official SR-GNN graph batching.** [Code](https://github.com/CRIPAC-DIG/SR-GNN/blob/master/pytorch_code/utils.py).
7. CRIPAC-DIG. **Official SR-GNN preprocessing.** [Code](https://github.com/CRIPAC-DIG/SR-GNN/blob/master/datasets/preprocess.py).
8. CRIPAC-DIG. **Official SR-GNN training entry point.** [Code](https://github.com/CRIPAC-DIG/SR-GNN/blob/master/pytorch_code/main.py).
9. Kang, W.-C. **Original SASRec implementation.** [Code](https://github.com/kang205/SASRec).
10. CSCI-566 project. **Audited final research source and result records**, commit `6da0dc81166ecd145df55c0e3c91dc3b1f0fad3b`. [Snapshot](https://github.com/CSCI-566-SBR/Self-Supervised-Session-Graph-Recommendation-with-SR-GNN/tree/6da0dc81166ecd145df55c0e3c91dc3b1f0fad3b).

## Appendix A. Complete canonical-run inventory

All 69 canonical runs are accounted for exactly once. The four accuracy columns below are percentages; noisy values average nine conditions within the run. Supporting settings show budget/rounding explicitly. Full paths and provenance appear in `run-inventory.csv`; all six ranking metrics for every condition appear in `all-condition-results.csv`.

{{RUN_TABLES}}

## Appendix B. Additional cutoff-10 results

These repeated-seed results are secondary to the poster's cutoff-20 focus. Complete condition-level values remain in the CSV supplement.

{{CUTOFF10}}

## Appendix C. Historical verification records and version reconciliation

{{HISTORICAL}}

The CPU and earlier GPU records are not additional independent seed replications and have no separately matched corruption record under their filenames. They are excluded from primary/supporting aggregates. This avoids mixing hardware/protocol verification with the aligned final comparison. The canonical seed-2028 `results.json` and its matching robustness record define the final comparison entry.

The proposal and midterm describe earlier stages, not completed final outcomes. Older poster figures summarized seed 2028 and used a radar synthesis. The latest revised poster uses five-seed noise sensitivity and intervention effects and acknowledges supporting ablations, but space constraints do not replace the full inventory reported here. Last-decimal poster/table discrepancies are resolved using unrounded JSON scores before aggregation; this report does not copy static rounded chart cells.

## Appendix D. Verification and reproducibility record

{{VERIFICATION}}

The builder checks that each canonical run has clean plus all nine noisy conditions, expected test population, finite ranking metrics, and matching recorded evaluation hashes within each dataset/condition. It verifies five primary seeds per model/dataset, shared clean training hashes among non-DA primary variants, and deliberately different DA training hashes with shared validation/test/mapping. It checks clean metrics against the matching training result within numerical tolerance. These are audits of recorded outputs and code-defined invariants, not a rerun of private-data preprocessing or GPU training.

The generated supplement contains:

- `run-inventory.csv`: all canonical runs, settings, selected epoch, runtime, diagnostics, and provenance.
- `all-condition-results.csv`: 690 run/condition rows with Recall/MRR/NDCG at 10 and 20 and relative degradation.
- `primary-summary.csv`: repeated-seed means and sample standard deviations, including mean-noisy scores and relative drops.
- `paired-effects.csv`: paired mean/std effects versus SR-GNN and direct masking/recency controls, with positive/negative seed counts.
- `condition-summary.csv`: primary model/dataset/condition means and sample standard deviations.
- `supporting-ablations.csv`: the nine additional seed-2028 runs without a fabricated standard deviation.
- `historical-records.csv`: the two additional verification records, excluded from replication counts.
- `training-history.csv`: all recorded epoch losses, validation metrics, learning rates, durations, and available augmentation/masking diagnostics.
- `run-configurations.json`: the full recorded configurations, model parameters, artifact metadata, and software for all canonical runs.
- `stratified-length-results.csv`: seed-2028 baseline/control metrics by observed prefix length.
- `source-records.json`: audit metadata and SHA-256 hashes of the committed JSON records.
- `figures/`: PNG previews and SVG scientific figures regenerated from numerical records.

Regenerate the report with `.venv/bin/python final-report/build_report.py` from the repository root. It reads the pinned Git snapshot and never trains, downloads datasets, changes branches, or pushes to GitHub. The HTML embeds its figures and can be read offline or printed to PDF. The optional source/CSV links require the accompanying files. The Markdown source and template remain editable.


## Appendix E. Prefix-length diagnostics

The repository also contains seed-2028 stratified evaluations for SR-GNN, SASRec, and SR-GNN-DA on both datasets. These reuse existing checkpoints and are not six additional trainings. Short prefixes have 1–3 clicks, medium 4–6, and long at least 7; the stored long-bucket upper bound is 1000, and the recorded bucket counts sum to the full test population in these files.

{{STRATIFIED_TABLE}}

The models generally have lower scores in longer-prefix subsets. Those subsets contain different examples and targets, so this observation does not isolate a causal effect of session length, exploratory drift, or an SSL mechanism. There are no matched repeated-seed SSL length-stratification records in this inventory. All six ranking metrics are preserved in the accompanying CSV.
