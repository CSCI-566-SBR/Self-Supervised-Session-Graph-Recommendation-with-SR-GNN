# Poster Presentation and Question Guide

This guide accompanies `poster-revised.html` and `poster-revised.pdf`. It is
intended to help every team member understand, present, and defend the project
individually. Do not memorize every number. Understand the experimental logic,
the direction of the findings, and the few headline values listed below.

## The project in one sentence

We tested how SR-GNN and related session recommenders respond to corrupted
clickstreams, then evaluated whether uniform or recency-aware contrastive
training improves clean recommendation accuracy or robustness.

## Thirty-second overview

Session recommenders infer the next item from a short anonymous click sequence.
We reproduced SR-GNN, compared it with SASRec and a simple deletion-augmented
SR-GNN baseline, and evaluated them on Diginetica and RetailRocket. We created
fixed deletion, substitution, and mixed test corruptions at 5%, 10%, and 20%.
Substitution was much more harmful than deletion. SASRec was the strongest
reference model. Recency-aware SSL produced a small, repeatable RetailRocket
Recall gain, but no general MRR or robustness advantage, and it did not
consistently outperform budget-matched uniform deletion.

## Suggested two-minute poster walkthrough

1. **Problem and research gap:** Session recommenders often see only a few
   anonymous clicks. Missing clicks and unrelated clicks may change the inferred
   intent, and it is unclear whether recency-aware SSL addresses that problem.
2. **Experimental control:** We use the same processed examples, candidate
   items, targets, corruptions, and metrics for every compared model.
3. **Figure 1:** As corruption increases, Recall decreases. Substitution is
   consistently more damaging than deletion on both datasets.
4. **SSL method:** The clean prefix graph produces the recommendation loss. Two
   augmented graphs pass through the same SR-GNN parameters and produce the
   masked InfoNCE loss. Uniform and recency-aware deletion receive the same
   deletion budget, and the two losses are optimized together.
5. **Figure 2:** The SR-GNN interventions do not help Diginetica. They give
   small RetailRocket Recall gains, but MRR changes remain around zero. Recency
   does not consistently beat uniform sampling.
6. **Overall result:** SASRec is strongest. The SSL result is dataset- and
   metric-dependent rather than a general robustness improvement.

## How to read the poster

### Problem, research gap, and objectives

- **RQ1:** How does SR-GNN compare with SASRec under the same evaluation?
- **RQ2:** Is substitution more damaging than deletion?
- **RQ3:** Does SSL help, and is recency weighting better than uniform
  perturbation when both delete the same amount?

The questions deliberately separate the reference-model comparison from the
test of our SR-GNN-based intervention.

### Experimental setup

- A processed example is an observed session prefix and one held-out next-item
  target.
- The target is never included in or changed by an augmentation.
- Diginetica and RetailRocket use chronological validation and test windows.
- Test corruptions are generated once and reused for every model. This prevents
  one model from receiving an easier noisy test set than another.
- The nine noisy conditions are deletion, substitution, and mixed corruption,
  each at 5%, 10%, and 20%.

### Models at a glance

All models receive the same observed session prefix and predict the same
held-out next item. Their main difference is how they represent the prefix or
how they are trained.

#### SR-GNN

SR-GNN converts the session sequence into a directed graph. Items are graph
nodes, and consecutive clicks create directed transitions. A gated graph neural
network passes information between connected items. The final session
representation combines the last observed item, which represents current
intent, with an attention-weighted summary of the whole session.

SR-GNN is our main baseline and the backbone used by the augmentation and SSL
variants.

#### SASRec

SASRec keeps the session as an ordered sequence instead of converting it into a
graph. It uses causal self-attention to learn which earlier clicks matter for
predicting the next item. “Causal” means that a position cannot use future
items. SASRec is a separate reference architecture rather than an SR-GNN
intervention.

#### SR-GNN-DA

SR-GNN-DA is the ordinary SR-GNN trained with deletion-augmented prefixes. It
uses the standard recommendation loss and does not use InfoNCE. This control
tests whether ordinary data augmentation can provide a benefit without
contrastive learning.

#### Uniform SSL

Uniform SSL retains the SR-GNN recommendation branch and adds two augmented
graph views for InfoNCE. Eligible transition occurrences receive equal deletion
weights. It is the fair SSL comparison for determining whether recency weighting
adds anything beyond contrastive training with random deletion.

#### Recency-aware SSL

Recency-aware SSL uses the same SR-GNN encoder and combined objective as Uniform
SSL. The difference is which transitions are more likely to be removed: older
transitions receive greater sampling weight, while the transition entering the
final observed item is protected. Uniform and recency-aware variants use the
same deletion budget.

#### Masked and unmasked SSL variants

“Masked” and “unmasked” describe the InfoNCE calculation, not different encoder
architectures. Unmasked SSL includes every training example in InfoNCE. The
identical-pair-masked variant uses only examples whose two augmented graphs
differ, removing excluded examples as both anchors and negative candidates.
Recommendation loss continues to use the clean graph for every example.

### Additional seed-2028 ablations

The poster's main comparison focuses on the variants evaluated across five
seeds. We also completed nine supporting single-seed experiments using seed
2028:

- unmasked uniform SSL on Diginetica at 10% and 20% deletion, with both
  nearest and stochastic rounding;
- masked recency-aware item substitution at 20% on Diginetica and
  RetailRocket; and
- unmasked recency-aware deletion on Diginetica at 10% with nearest and
  stochastic rounding, plus 20% with stochastic rounding.

These runs explored alternative augmentation choices, but they did not show a
consistent accuracy or robustness advantage. Treat them as supporting
ablations rather than evidence on the same level as the five-seed comparisons.

At evaluation time, SSL view generation and InfoNCE are not needed. The trained
SR-GNN encoder scores the clean or fixed-corruption test prefix in the ordinary
next-item prediction path.

### Evaluation metrics

The first poster column summarizes these definitions in the Evaluation Protocol
block. Its purpose is to make the metrics, fixed-target rule, and five-seed
reporting visible without interrupting the results figures.

**Recall@20** asks whether the correct next item appears anywhere in the top 20.
It measures retrieval success but does not care whether the item is ranked first
or twentieth.

**MRR@20** is the reciprocal rank of the correct item when it appears in the
top 20. It rewards placing the correct item near the top.

Example: if the target is ranked fourth, Recall@20 is 1 and MRR@20 is 1/4. If
the target is outside the top 20, both values are 0 for that example.

### Five-seed evaluation

The five seeds are 2024, 2025, 2026, 2027, and 2028. Each seed changes training
randomness while the data and evaluation protocol remain fixed. We report all
five rather than choosing the best run.

The mean describes the average result. Standard deviation describes how much
the result varied across runs. Five seeds provide stronger descriptive evidence
than one run, but we did not perform formal significance or equivalence tests.

## Figure 1: noise-sensitivity curves

### What the chart contains

- **X-axis:** percentage of corrupted clicks: 5%, 10%, and 20%.
- **Y-axis:** relative decrease in Recall@20 from the clean SR-GNN score.
- **Lines:** deletion, mixed corruption, and substitution.
- **Panels:** Diginetica and RetailRocket.
- **Error bars:** standard deviation across the five seeds.

The chart uses relative degradation:

```text
(clean Recall - corrupted Recall) / clean Recall × 100
```

### What it shows

- Greater corruption causes greater degradation.
- Substitution is the most harmful condition at every displayed rate.
- Deletion is much less damaging.
- The same qualitative pattern appears on both datasets.

At 20% corruption:

- Diginetica: substitution decreases Recall by 17.72%; deletion by 2.26%.
- RetailRocket: substitution decreases Recall by 11.10%; deletion by 1.19%.

### What it does not prove

The chart shows an empirical pattern, not an isolated causal mechanism. It is
reasonable to explain that substitution changes item identities and graph
transitions, while deletion only removes context. Do not claim that we proved a
specific internal attention or message-passing failure.

## Figure 2: SR-GNN intervention effects

### Why SR-GNN is the reference here

SR-GNN-DA and the SSL variants are interventions built on the SR-GNN training
setup or encoder. Comparing each one with plain SR-GNN directly tests whether
the intervention helped. SASRec is a different architecture and is therefore
reported separately as a reference model.

### How to read the chart

- The four displayed interventions are SR-GNN-DA, unmasked Recency SSL,
  Masked Recency, and Masked Uniform.
- Each cell is a percentage-point change from plain SR-GNN.
- Positive/green values mean better than SR-GNN.
- Negative/orange values mean worse than SR-GNN.
- `Clean R` and `Clean MRR` use the clean test set.
- `Noisy R` and `Noisy MRR` average the nine fixed noisy conditions.
- The left panel is Diginetica; the right panel is RetailRocket.

These are differences between five-seed means. The chart summarizes effect
direction and size; it is not a formal confidence or significance plot.

### What it shows

- Every displayed Diginetica intervention is at or below SR-GNN.
- Unmasked recency SSL has the largest Diginetica deficit.
- Masking recovers much of that deficit, but does not clearly surpass SR-GNN.
- RetailRocket interventions provide small Recall gains.
- RetailRocket MRR changes remain close to zero.
- Uniform and recency-aware masked deletion remain very close, so the evidence
  does not establish a consistent recency advantage.

The poster uses this intervention chart instead of a radar chart because the
zero reference makes the direction and size of each change explicit. It also
uses the five-seed noise curves instead of the single-seed robustness heatmap so
that the main figures reflect the final repeated experiments.

## Results worth remembering

Do not memorize the complete experiment table. Remember these conclusions and
headline values:

1. **SASRec was strongest overall.** Compared with SR-GNN, clean Recall was
   approximately +2.63 percentage points on Diginetica and +2.77 points on
   RetailRocket. It also led the corrupted Recall and MRR comparisons.
2. **Substitution was much more harmful than deletion.** At 20% Diginetica
   corruption, the relative Recall decreases were 17.72% versus 2.26%.
3. **Recency SSL had one repeatable positive result.** RetailRocket Recall
   increased by +0.196 points clean and +0.203 points averaged across noisy
   conditions. Mean MRR did not improve.
4. **SR-GNN-DA was competitive.** Its RetailRocket Recall gains were slightly
   larger: approximately +0.236 points clean and +0.264 points noisy.
5. **There was no general SSL or recency advantage.** Diginetica did not
   improve, and recency did not consistently beat uniform sampling.

## Important distinctions

### Percent versus percentage points

If Recall moves from 50% to 51%, that is an increase of **1 percentage point**,
not 1%. The relative increase is 2% because 1/50 = 0.02.

Figure 1 reports relative percent degradation. Figure 2 reports percentage-point
differences. Say which one you mean.

### Accuracy versus robustness

A model can have higher accuracy on every corrupted test set simply because it
started with higher clean accuracy. That does not automatically mean it loses a
smaller fraction of its performance under noise.

- **Absolute corrupted accuracy:** the score obtained on a corrupted test set.
- **Relative degradation:** how much the corrupted score falls relative to that
  model's own clean score.

Our strongest defensible SSL result is a small RetailRocket absolute Recall
gain. It is not a general robustness improvement.

### Training augmentation versus robustness corruption

- **Training augmentation** is stochastic and creates SSL views during
  training.
- **Robustness corruption** is generated once for evaluation and kept identical
  across models.

They serve different purposes and should not be described interchangeably.

### Uniform versus recency-aware deletion

Both methods receive the same deletion budget. Uniform deletion assigns equal
sampling weights to eligible transition occurrences. Recency-aware deletion
assigns larger weights to older transitions and protects the final observed
item's incoming transition. In the reported SSL experiments, the budget is 20%,
the recency exponent is 2, the SSL loss weight is 0.01, and the InfoNCE
temperature is 0.2. Matching the budget ensures that a result cannot be
explained merely by one method deleting less information.

### Identical-pair masking

The recommendation branch always uses the clean prefix graph. The SSL branch
uses two independently augmented graphs encoded by the same SR-GNN parameters.

For short sessions, rounding or repeated transitions can produce two graph
views that are identical. The masked InfoNCE loss uses only examples whose two
augmented graphs differ, removing excluded examples as both anchors and
negative candidates. Recommendation loss still uses the clean graph for every
training example.

Masking recovered much of the Diginetica SSL deficit, but it also changes the
negative pool and effective SSL loss scale. Do not claim that the experiment
isolates one unique reason for the recovery.

## Likely questions and defensible answers

### Why did you choose SR-GNN?

SR-GNN is a foundational session-based graph recommender. It converts each
anonymous session into a directed graph, applies gated graph propagation, and
combines the final-click representation with an attention-weighted global
session representation. It is a natural base for graph augmentations and SSL.

### Why include SASRec?

SASRec is a strong sequential self-attention reference with a different
inductive bias. Comparing it on the same processed data shows whether graph
structure itself provides an advantage under our evaluation. In our results,
SASRec was strongest overall.

### What is SR-GNN-DA?

SR-GNN-DA is a simpler data-augmentation baseline trained with deletion-augmented
sessions but without the contrastive InfoNCE objective. It helps determine
whether gains require SSL or can come from ordinary augmentation.

### Why use chronological splitting?

Recommendation predicts future behavior from earlier behavior. Chronological
splitting better reflects that direction and avoids allowing later sessions to
influence earlier evaluation. Validation is used for checkpoint selection; test
data is reserved for final evaluation.

### How did you prevent target leakage?

Every example contains an observed prefix and a separate held-out next-item
target. Graph construction and augmentation operate only on the prefix. The
target is neither inserted into nor modified by the model input.

### Why use five seeds?

Small differences may arise from initialization, batch order, and stochastic
augmentation. Five fixed seeds show whether a result repeats instead of relying
on one favorable run. We report all agreed seeds.

### Did SSL work?

The accurate answer is: partially and only on one metric/dataset. Recency SSL
produced a small, repeatable RetailRocket Recall gain, but no mean MRR gain. It
reduced Diginetica accuracy, and it did not establish a general robustness or
recency-over-uniform advantage.

### Why might substitution be worse than deletion?

Deletion removes some observed context. Substitution adds an incorrect item and
may also create incorrect graph transitions or attention inputs. The experiment
shows the larger substitution effect, but it does not isolate which internal
operation causes it.

### Why might the SSL result differ between datasets?

Possible explanations include differences in session-length distributions,
item frequency, graph structure, sparsity, and the proportion of views that
actually change. These are hypotheses; the current experiments establish
dataset dependence but do not identify one definitive cause.

### Why did masking help Diginetica but not clearly RetailRocket?

Masking removes unchanged pairs from the contrastive task. That recovered much
of Diginetica's unmasked SSL penalty. Its effect also depends on how many pairs
are masked and how the negative pool and effective loss scale change, which may
differ across datasets.

### Why not claim that SASRec is more robust?

SASRec has higher absolute corrupted accuracy and lower degradation in the
completed comparisons, but architecture, optimization, and clean starting
accuracy all differ. We can report the measured advantage; we should not claim
that attention is inherently noise-proof or that one mechanism caused it.

### Are these improvements statistically significant?

We report five-seed means, standard deviations, and paired directions as
descriptive evidence. We did not perform formal hypothesis or equivalence
tests, so we should not use the word “significant” in its statistical sense.

### Why are the poster's main figures different from the earlier Canva draft?

The earlier robustness heatmap and cross-model curves summarized seed 2028 and
the radar charts compressed several unlike measurements onto common axes. The
revised poster keeps the cleaner section structure but uses figures based on all
five seeds. Figure 1 explains how noise severity affects SR-GNN. Figure 2 tests
whether the SR-GNN interventions helped. Each figure therefore answers one of
the central research questions directly.

### What is the main contribution if SSL did not win?

The contribution is a controlled evaluation: a reproduced SR-GNN baseline,
fixed clean and corrupted test artifacts, budget-matched uniform and
recency-aware SSL, five-seed comparisons, and evidence showing where the method
does and does not help. A well-supported negative or mixed result is still a
valid research result.

### What would you do next?

Reasonable next steps include understanding why many short-session views remain
unchanged, tuning the SSL weight using validation data, testing augmentation
policies that preserve current intent while creating meaningful view diversity,
and running formal paired statistical analysis. These are future directions,
not completed results.

## Statements to avoid

Do not say:

- “Recency SSL solves clickstream noise.”
- “The SSL model is more robust on both datasets.”
- “Recency is better than uniform.”
- “Masking proves identical views were causing collapse.”
- “Substitution corrupts message passing, and that is definitely the cause.”
- “The results are statistically significant.”

Prefer:

- “We observed a small, repeatable RetailRocket Recall gain.”
- “We did not observe a general MRR or robustness advantage.”
- “Substitution produced the largest measured degradation.”
- “Masking recovered much of the Diginetica deficit, but the mechanism was not
  isolated.”
- “The five-seed results provide descriptive evidence.”

## Individual preparation checklist

Every team member should be able to explain:

- the prefix/target task and how leakage is prevented;
- how an SR-GNN session graph is constructed at a high level;
- the difference between Recall@20 and MRR@20;
- why test corruptions are fixed across models;
- the difference between training augmentation and evaluation corruption;
- what Figure 1's axes and lines mean;
- what Figure 2's zero reference and colors mean;
- why SASRec is reported separately from SR-GNN interventions;
- the main positive result and the main negative result;
- why higher corrupted accuracy is not automatically greater robustness;
- the limitations and what the team would test next.

Before presenting, each teammate should practice the thirty-second overview and
answer “Did SSL work?” without overclaiming.
