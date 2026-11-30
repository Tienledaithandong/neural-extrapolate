# Phase 1A Failure-Prediction Protocol

Status: proposed, exploratory, and dependent on observing enough model
failures. No predictor has been fitted.

This experiment asks whether graph-level BFS rollout failure is associated
with computational depth, graph topology, or oracle-conditioned transition
error with latent carryover. It is not a confirmatory test of the H1-H3
theory and it is not a deployable failure-warning system in Phase 1A.
No predictor is fitted under the current implementation authorization.

## 1. Data source and leakage boundary

Predictor rows are whole graphs, never individual nodes or timesteps.

| Split | Role |
|---|---|
| IID validation | secondary descriptive failure prevalence only; never model selection |
| Development diagnostic | primary predictor development and evaluation |
| Reserved OOD test | forbidden; never generated or opened |

Each seed's checkpoint is selected independently on the 48-graph internal
tune split before the development diagnostic split is opened. IID validation
is not used for this selection, and no seed is selected by performance. The
primary predictor analysis uses pre-specified seed 42; seeds 43 and 44 are
descriptive robustness checks. Rows from different seeds are never pooled as
independent samples.

The development diagnostic split has BFS depth 9-16 while training has
depth 1-8. It is a near-OOD development resource. Results from it are
labeled exploratory and must not be presented as IID generalization or as
the reserved OOD result.

## 2. Targets

For each graph `g` in the predictor split, define the normalized first-reach
error

```text
err(g) = (1 / n_g) * sum_v 1[ tauhat_gv != tau_gv ],
```

where an unreachable node is correct only if it is never predicted reached.
The two targets are:

```text
failure(g) = 1[ err(g) > 0 ]
error(g)   = err(g).
```

`failure` is the primary binary target. `error` is a secondary continuous
target. A graph with one wrong node and a graph with every node wrong are
both `failure = 1`; the continuous target preserves that difference.

Graph exact success is the complement of `failure`. The target is computed
from the autonomous rollout, not from oracle-conditioned inputs.

## 3. Predictors

Five pre-specified feature sets are compared. These predictors are **not
fitted or run in the Phase 1A implementation task** (`fitting_authorized =
false`); only their definitions and evaluation rules are frozen.

| ID | Name | Features | Availability |
|---|---|---|---|
| P0 | `P0_basic_structural` | `n`, `m`, density | observable basic structural baseline |
| P1 | `P1_oracle_depth` | exact BFS depth | oracle-assisted |
| P2 | `P2_observable_topology` | topology statistics | observable, deployable |
| P3 | `P3_oracle_local_error` | oracle-conditioned transition-error summaries | oracle-assisted |
| P4 | `P4_combined_oracle_assisted` | P1 + P2 + P3 | mixed; not deployable |

### 3.1 P1: computational depth

`P1_oracle_depth` contains `depth` and `log1p(depth)`. Depth is the exact BFS
depth from the source. It requires running the oracle, so P1 is an
oracle-assisted diagnostic. A deployable depth estimate is not available in
Phase 1A.

### 3.2 P2: observable topology

`P2_observable_topology` contains only features computable from the graph
and source without running BFS:

- `log1p(n)`, `log1p(m)`, density;
- mean degree, maximum degree, degree variance;
- number of weakly connected components;
- average clustering coefficient (undirected projection);
- directedness indicator;
- source out-degree.

No distance, diameter, eccentricity, reachable fraction, depth, or
oracle-derived feature is allowed in P2. Degree and component features are
structural, not target leakage.

### 3.3 P3: oracle-conditioned transition error

`P3_oracle_local_error` summarizes the **oracle-conditioned transition error
with latent carryover**. The features are:

- mean balanced error over rounds with both classes;
- maximum balanced error;
- error at the first predicted round;
- error at the final predicted round;
- monotonicity-correction rate, kept as a separate feature.

Every P3 feature uses oracle next-state targets or oracle state inputs and
the carried latent state. P3 is oracle-assisted and cannot be computed at
deployment without the algorithm's answer. It is not a pure local or
Markovian error probe; reports must use the full diagnostic label.

If a graph has no round with both classes, its mean and maximum balanced
error are undefined. Such a graph is excluded from P3 and P4 analyses; the
exclusion count is reported, and no value is imputed. The P4-versus-P1
contrast uses the intersection of graphs where P4 is defined, so the paired
difference is computed on one fixed row set.

### 3.4 P4: combined

`P4_combined_oracle_assisted` concatenates P1, P2, and P3. It is also
oracle-assisted because it contains P1 and P3, and is not deployable. If P4
does not outperform simpler sets, that is a negative result and must be
reported.

## 4. Predictor models

Only two low-capacity estimators are used:

| Target | Estimator | Fixed regularization |
|---|---|---|
| binary failure | L2 logistic regression | `C = 1.0` |
| continuous error | ridge regression | `alpha = 1.0` |

All preprocessing is fitted **inside each training fold**: imputation (if
needed), standardization means and standard deviations, and any other
transformation are estimated from that fold's training rows only and then
applied unchanged to its test rows. No target, test-fold statistic, or
full-dataset statistic enters preprocessing. No feature selection,
interaction search, polynomial expansion, tree ensemble, boosting, or
hyperparameter tuning is performed. The same fold-local preprocessing rule is
applied to every feature set.

The logistic intercept is fitted; no class weighting is used, so predicted
probabilities remain comparable for log loss and Brier score. Balanced
accuracy is reported alongside those proper scoring rules.

## 5. Cross-validation and grouping

Use five graph-grouped folds. The grouping key is the exact isomorphism-
class identifier from the dataset audit; if a graph has no isomorphic
partner, its structure hash is the group. A group never appears in both
training and test folds.

Fold assignment is stratified by family and, for the binary target, by
failure status where possible. The fold seed is fixed before seeing model
outcomes. There is no random node-level or timestep-level split.

Each graph contributes one row per reported seed, but the primary analysis
does not pool seed rows as independent samples. The primary exploratory row
set is the pre-specified seed 42, frozen before the diagnostic split is
opened; seeds 43 and 44 are descriptive robustness checks. No seed is chosen
because it performed better. Graph-grouped folds are fixed before outcomes
are inspected and are reused across predictor comparisons.

## 6. Metrics and comparisons

Binary target:

- log loss (primary proper scoring rule);
- Brier score;
- AUC;
- balanced accuracy at threshold 0.5;
- precision and recall at threshold 0.5, reported but not tuned.

Continuous target:

- mean absolute error;
- root mean squared error;
- R-squared, with the caveat that it is unstable at small sample sizes.

Primary contrast: P4 versus P1 on binary log loss. Secondary contrasts: P4
versus P2, P4 versus P3, and P1 versus P2. Every paired comparison uses the
**identical eligible graph groups** and the same fold assignment for both
predictors. If P3/P4 are undefined for a graph, that graph is excluded from
both sides of the affected contrast, and the exclusion count is reported; no
imputation or predictor-specific row set is allowed. Report paired differences
with 95% percentile intervals from 1,000 graph-level bootstrap resamples.
Apply Holm correction to the secondary p-values; label uncorrected
exploratory intervals as such.

Do not declare a predictor useful from a single favorable fold, a single
metric, or an in-sample fit.

## 7. Insufficient-variation rule

The binary experiment is declared **inconclusive** if any of the following
holds in the evaluation split:

- fewer than 10 failures or fewer than 10 successes;
- failure prevalence below 0.10 or above 0.90;
- fewer than five graph groups per fold on average;
- the selected model has no autonomous failures.

No synthetic failures, no relabeling, no threshold changes, and no
oversampling are allowed to rescue the experiment. The continuous target
may still be reported descriptively, but it cannot substitute for the
pre-registered binary conclusion.

## 8. Interpretation boundaries

- P1 and P3 are oracle-assisted. A positive association does not imply a
  deployable predictor.
- P2 is observable, but graph topology alone may be confounded with size,
  family, depth, and source placement.
- The diagnostic split is not IID and is not the reserved OOD test.
- A predictor association is not a causal explanation of rollout failure.
- The experiment cannot establish that depth, local error, or topology
  causes failure; it can only estimate predictive association.
- No predictor result is a Phase 1A gate. Failure prediction is
  exploratory until a separately frozen protocol and a larger sample are
  approved.

## 9. Outputs

The analysis writes graph-level rows, fold assignments, standardization
parameters, fitted coefficients, per-fold and pooled metrics, bootstrap
intervals, and a machine-readable inconclusive flag. Raw rows are retained
so the analysis can be recomputed without refitting the neural model.

## 10. Prohibited practices

- Treating nodes or rounds as independent samples.
- Splitting isomorphic graphs across folds.
- Selecting features after seeing diagnostic results.
- Tuning `C`, `alpha`, thresholds, or folds against the diagnostic split.
- Using the reserved OOD seed or any OOD target.
- Describing P1, P3, or P4 as deployable.
- Manufacturing failures or lowering the inconclusive threshold.
