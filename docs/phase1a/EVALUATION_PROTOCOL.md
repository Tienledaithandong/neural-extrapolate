# Phase 1A Evaluation Protocol

Status: proposed; no measurements exist.
Primary task: BFS. Primary split for gates: IID validation.

This protocol defines metrics before any model is trained. It distinguishes
oracle-conditioned transition error with latent carryover from autonomous
rollout error and keeps oracle-assisted diagnostics separate from deployable
evaluation. It also separates raw predictions from monotonicity-corrected
predictions and from the derived and auxiliary frontiers.

## 1. Evaluation modes

| Mode | Input state | Hidden state | Use |
|---|---|---|---|
| `oracle_conditioned` | oracle state at every round | carried model hidden | oracle-conditioned transition diagnostic |
| state reset (not implemented) | oracle state, fresh encoder | none | explicit-state Markovian diagnostic; not Phase 1A |
| `autonomous` | model hard state after `t=0` | carried model hidden | primary execution and gates |

`oracle_conditioned` is not an oracle hidden-state intervention. It gives
the model the correct observed state but leaves the latent GRU state as a
learned, unobservable object. Reports must use the exact label
**oracle-conditioned transition error with latent carryover**. It is not a
pure local one-step transition error, because the carried latent state makes
the diagnostic history-dependent. No Markovian or memoryless model is
claimed or evaluated.

A state-reset model would be a different model class. It is listed to
prevent a future report from calling a reset model the recurrent baseline.
It is not trained, evaluated, or used for a gate in Phase 1A.

### 1.1 Split roles and selection isolation

- **Tiny overfit:** G5 only. It is training data, not a generalization measure.
  It is evaluated every 500 steps; G5 uses the first all-exact checkpoint, or
  fails at 5,000 steps.
- **Train pool:** 192 optimization graphs plus 48 internal tune graphs. The
  internal tune graphs select the early-stopping checkpoint **for each seed
  independently**. They are not used to choose a best seed and are not a
  reported endpoint split.
- **IID validation:** untouched by early stopping, learning-rate scheduling,
  checkpoint selection, seed selection, feature selection, or threshold
  selection. It is read once for G6/G7 after the checkpoint is frozen.
- **Development diagnostic:** opened only after all three checkpoints are
  frozen. The primary exploratory analysis uses the pre-specified seed 42; all
  three seeds are reported descriptively. No seed is selected by performance.

If any validation metric is consulted before checkpoint freeze, the affected
G6/G7 result is invalid and must be reported as such, not repaired by rerunning
until it passes.

### 1.2 Prediction representations

Five representations are kept distinct at every node and round:

| Name | Definition | Use |
|---|---|---|
| `raw_logit` | visited logit before threshold or correction | uncertainty, calibration diagnostics |
| `raw_thresholded` | `1[raw_logit > 0]` | raw correctness; **G6** |
| `monotonicity_corrected` | `previous_corrected OR raw_thresholded` | autonomous rollout; **G7**, G5 graph exactness |
| `derived_frontier` | `corrected AND NOT previous_corrected` | frontier metrics and rollout feedback |
| `auxiliary_frontier` | `1[auxiliary_frontier_logit > 0]` | separate diagnostic; never substitutes for derived frontier |

Oracle truth enters only the observed input and the comparison target. It is
never ORed into the corrected state: the correction always uses the previous
*corrected prediction*. Thus a node that the oracle visited but the model did
not predict is a raw miss, not a silent correct prediction.

Every monotonicity correction is counted. Report correction count and rate;
because the correction is a monotone OR, the correction count is also the
raw-versus-corrected disagreement count. A node that is correct only after
correction is not a raw correct prediction. Gate mapping:
G6 uses raw thresholded visited accuracy; G7 and G5 use graph-exact first
reach from the corrected autonomous rollout. G2 uses exact controls; G3 uses
the parameter count; G4 uses representation-specific mismatch checks.

## 2. Time indexing and budget

Round `t = 0` is the given initial state: the source only. Metrics use
`t = 1, ..., n_g`, where `n_g` is the number of nodes in graph `g`. The
rollout budget is

```text
T_max(g) = n_g.
```

It is a structural upper bound, not the oracle depth. The model is never
given the BFS depth or the oracle terminal round.

The fixed-budget rollout continues to `T_max(g)` even if the predicted
frontier first becomes empty. Under the monotonic visited rule, an empty
frontier means no later new visits, so continuing cannot create new reach
events; it does make premature convergence measurable. The first empty
predicted frontier is also reported as `predicted_convergence_step`.

A batched implementation may run to `max_g n_g` for efficiency, but every
graph is truncated at its own `n_g` before first-reach, graph-exact, and
unreachable-node metrics. A prediction made in a padded round after `n_g`
never counts as a reach event. This is enforced by passing the per-graph node
count to `first_reach_from_rollout`.

## 3. Notation

For graph `g`, node `v`, and round `t`:

- `r_gvt` in `{0,1}` is the oracle visited state;
- `f_gvt` in `{0,1}` is the oracle frontier;
- `rhat_gvt` and `fhat_gvt` are the autonomous hard states;
- `tau_gv` is the oracle first-reach time, `inf` for unreachable;
- `tauhat_gv` is the predicted first-reach time, `never` if not visited by
  `T_max(g)`;
- `R_g` is the set of reachable nodes;
- `U_g` is the set of unreachable nodes;
- `n_g = |V_g|`.

All node-round metrics below include every node, including unreachable
nodes, unless a reachable/unreachable mask is stated explicitly.

## 4. Balanced visited-state accuracy

Pool all node-round pairs over the evaluated split:

```text
P  = sum r_gvt
N  = sum (1 - r_gvt)
TP = sum r_gvt * rhat_gvt
TN = sum (1 - r_gvt) * (1 - rhat_gvt)
FP = N - TN
FN = P - TP
BA = 0.5 * (TP / P + TN / N).
```

This is a micro average over node-round pairs. `TPR = TP/P` and
`TNR = TN/N` are reported separately.

The G6 statistic uses **raw thresholded** visited states under
`oracle_conditioned` inputs, so it measures the oracle-conditioned transition
accuracy with latent carryover. Autonomous balanced accuracy is reported as a
secondary rollout diagnostic, not as G6. Corrected states and auxiliary
frontier states cannot be substituted for the raw G6 statistic.

If `P = 0` or `N = 0`, `BA` is `n/a`, not zero or one. A gate that requires
`BA >= 0.98` is invalid if either class is absent; the correct result is
inconclusive, not a pass by convention.

A graph-macro version is also reported, but it is not the gate statistic:
compute `BA_g` for each graph with both classes, then average over those
graphs. Report the number of graphs included and excluded.

## 5. Frontier precision, recall, and F1

For the derived frontier and the oracle frontier, pool counts over
graph-round pairs, excluding only rounds where both the oracle frontier and
the predicted frontier are empty. A round with an empty oracle frontier and
a nonempty prediction still contributes a false positive.

```text
TP_f = sum f_gvt * fhat_gvt
FP_f = sum (1 - f_gvt) * fhat_gvt
FN_f = sum f_gvt * (1 - fhat_gvt)
precision = TP_f / (TP_f + FP_f)
recall    = TP_f / (TP_f + FN_f)
F1        = 2 * precision * recall / (precision + recall).
```

Empty-empty rounds carry no frontier information and are excluded from the
primary F1. Report:

- `nonempty_target_rounds` and `nonempty_predicted_rounds`;
- `empty_frontier_accuracy`: among rounds with an empty oracle frontier,
  the fraction where the predicted frontier is also empty;
- `terminal_empty_accuracy`: the same check at the oracle terminal round.

When either precision or recall has a zero denominator, report `n/a`. Do
not silently turn an empty denominator into zero.

The primary frontier metric uses the derived frontier, not the auxiliary
frontier head. The auxiliary head is reported separately so that an
inconsistent head cannot inflate the execution metric.

## 6. Graph exact first-reach accuracy

A graph is exact iff:

```text
for every reachable v:   tauhat_gv = tau_gv
for every unreachable v: tauhat_gv = never.
```

The source is exact at `t = 0` by construction. The graph exact indicator is
`1` only if all nodes satisfy both conditions. The primary statistic is the
fraction of exact graphs in the split. Per-family, per-depth, and
per-directedness exact rates are reported as secondary breakdowns.

This is intentionally strict. A model can have high node accuracy and still
fail most graphs if its errors are spread across nodes.

## 7. Unreachable-node false-positive rate

For each unreachable node:

```text
ever_fp(v) = 1 if any rhat_gvt = 1 for t >= 1, else 0
final_fp(v) = 1 if rhat_gv,n_g = 1, else 0
```

Report both rates over all unreachable nodes. If a split has no unreachable
nodes, the rate is `n/a`; do not report zero as if it were measured. The
ever-FP rate is the primary unreachable statistic because a transient false
reach is still an algorithmic execution error.

## 8. Oracle-conditioned transition error with latent carryover

For `oracle_conditioned` inputs, at round `t` and node `v`, define the hard
error for the **raw thresholded** visited state

```text
e_gvt = 1[ rhat_gvt != r_gvt ].
```

Report:

```text
Hamming_t = mean over nodes and graphs of e_gvt
Balanced_t = 0.5 * (FN_t / P_t + FP_t / N_t),
```

when both classes are present; otherwise `n/a`. Average over `t` and report
the first-round, middle-round, and final-round values. The primary local
transition number is the mean `Balanced_t` over rounds with both classes,
with the number of included rounds recorded.

This metric conditions on the oracle observed state but carries the learned
latent state. It is not a pure local transition error and is not a Markovian
model. It is a diagnostic ceiling, not an autonomous performance claim.
Corrected and auxiliary outputs are reported separately and are never counted
as raw transition correctness.

## 9. Autonomous rollout error

At each round, compute Hamming and balanced error exactly as above but with
states produced by the autonomous rollout. Report:

- `rollout_error_mean`: mean Hamming error over `t = 1..n_g`;
- `rollout_balanced_error_mean`: mean balanced error over rounds with both
  classes;
- `rollout_error_final`: Hamming error at `t = n_g`;
- `error_auc`: normalized area under the per-round Hamming error curve,
  divided by `n_g`.

G6 uses the raw-thresholded balanced visited-state accuracy under
`oracle_conditioned` inputs, not the area under the curve. The autonomous
balanced accuracy and error curve are reported to show rollout behavior; G7
is the autonomous corrected exactness gate.

## 10. First error step

For each graph,

```text
first_error(g) = min { t in [1, n_g] : any v has rhat_gvt != r_gvt },
```

or `none` if no mismatch. Report the fraction of error-free graphs, the
median and interquartile range of `first_error` among graphs with an error,
and a histogram by round. Do not average `none` as if it were a number.

A first error at round 1 means the model failed the first transition. A
late first error means the rollout was locally correct for several rounds
before drifting.

## 11. Premature, delayed, and missed reach

For each reachable node:

```text
early   if tauhat < tau
exact   if tauhat = tau
late    if tau < tauhat <= n_g
missed  if tauhat = never.
```

The four categories partition reachable nodes. Report each count and rate
over reachable nodes. The premature-reach rate is the `early` fraction; the
delayed-reach rate is the `late` fraction; missed reach is reported
separately and is not folded into delayed.

Also report mean signed step error `tauhat - tau` over non-missed reachable
nodes and the distribution of absolute step error. For unreachable nodes,
use the ever-FP rate from Section 7 instead of a reach-time difference.

## 12. Predicted convergence

```text
predicted_convergence(g) = min { t >= 1 : fhat_gvt is empty },
```

or `none` if no empty frontier occurs by `n_g`. Report exact agreement with
the oracle terminal round as a secondary diagnostic. This is not a primary
gate because premature empty frontiers are already penalized by exact
first-reach and missed reach.

## 13. Permutation equivariance error

For selected graphs, apply a random node permutation `P` to node features
and edge endpoints, rerun the model, and compare.

Hard-state error:

```text
permutation_mismatches = count of nodes/rounds where
    r(PG)(t) != P r(G)(t) or f(PG)(t) != P f(G)(t).
```

Float error:

```text
permutation_logit_max_abs = max | logit_r(PG)(t) - P logit_r(G)(t) |.
```

Check up to 20 graphs per split, using all 12 tiny graphs because that split
has fewer than 20. Include directed and disconnected graphs and a fixed
permutation seed. Report hard-state mismatches and the maximum float error. The numerical tolerance is `1e-5` for FP32 logits. Hard states
have no tolerance: they must match exactly.

The model has no positional encoding, so a non-negligible error indicates
an implementation or batching bug, not an expected limitation.

## 14. Aggregation and uncertainty

- Primary gate statistics are computed on the IID validation split after
  checkpoint freeze; that split is never used for tuning or selection.
- Tiny-set exactness is computed on the tiny split only.
- Diagnostic failure-prediction metrics are graph-level and exploratory.
- Report per-family, per-depth-bin, and directed/undirected breakdowns.
- Report graph-level bootstrap 95% percentile intervals with 1,000
  resamples for exact rate, BA, F1, and unreachable FPR. Resample graphs,
  never nodes or rounds.
- Do not report a single pooled node count as the effective sample size for
  a graph-level claim.

## 15. Why final reachability accuracy is insufficient

A predictor that marks every node visited at every round can achieve high
raw accuracy on connected BFS graphs, because most late-round labels are
positive. It has zero true-negative rate, poor frontier precision, and
incorrect first-reach times for every non-source node. Final reachability
also hides premature and delayed reach: a node reached at round 2 instead of
round 6 is wrong for a depth experiment even though the final mask is right.

Phase 1A therefore requires all of:

- balanced visited-state accuracy;
- frontier precision/recall/F1;
- graph exact first-reach accuracy;
- unreachable false-positive rate;
- premature/delayed/missed reach rates;
- first-error-step distribution;
- permutation checks.

## 16. Empty-class and numerical rules

- Hard threshold: `sigmoid(logit) > 0.5` (equivalently `logit > 0`) is visited.
- FP32 arithmetic; no tolerance for hard states or graph exactness.
- Float permutation tolerance: `1e-5` maximum absolute logit difference.
- `n/a` for undefined denominators; never silently substitute zero.
- Ties in max aggregation do not change the aggregate value; do not
  introduce tie-breaking labels.
- Predecessor sets are not evaluated in Phase 1A. No selected-predecessor
  metric is computed.

## 17. Checkpoint evaluation runner

The guarded runner is `experiments/phase1a/evaluate_checkpoint.py`. It validates
the protocol hash, human/execution approvals, explicit `dataset_access` and
`evaluation` authorization, explicit `ood_evaluation = false`, approved split,
approved stage, model seed, and dataset content hash **before** loading the
dataset. It accepts only `tiny` or `validation_iid` and refuses GPU use unless
`gpu_authorized` is true. Its output records raw G6, corrected G7, both
correction counts/rates, frontier F1, and unreachable false positives; it does
not average seeds or substitute an auxiliary frontier.

Proposed command (not authorized, not run):

```text
python experiments/phase1a/evaluate_checkpoint.py \
  --config configs/phase1a/proposed_protocol.json \
  --dataset data/phase1a/v0 \
  --checkpoint results/phase1a/main-seed42/checkpoint.pt \
  --seed 42 --split validation_iid --device cpu \
  --output results/phase1a/eval-seed42.json \
  --authorization <evaluation-authorization.json>
```
