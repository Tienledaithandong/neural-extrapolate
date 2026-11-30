# Research Plan

Status: Phase 0 complete with a GO for Phase 1 planning. No Phase 1 training is
authorized. This document is a plan, not a result.

## 1. Question

Can the extrapolation failures of recurrent graph neural algorithmic reasoners
be predicted by separately measuring:

1. **computational depth** - how many synchronous algorithm rounds an instance
   requires;
2. **local transition error** - how often the model's one-step update disagrees
   with the exact reference transition, given the model's current state;
3. **graph topology** - size, degree structure, connectivity, clustering, and
   related graph descriptors?

The scientific target is prediction and decomposition, not a new benchmark
score. "Failure" must be defined before seeing confirmatory outcomes.

## 2. Hypotheses and falsification

These are project hypotheses. None is established by Phase 0.

- **H1 (depth).** After controlling for graph size and topology, instances that
  require more synchronous rounds have higher failure rates and larger errors.
- **H2 (local transition error).** Teacher-forced local transition error adds
  out-of-sample predictive information about graph-level failure beyond depth
  and topology.
- **H3 (topology).** Observable topology descriptors add out-of-sample
  predictive information beyond depth and local transition error.
- **H0 (null).** None of the three components adds information beyond a
  size-only baseline.

Falsification rules, to be frozen in the Phase 1 protocol:

- H1 is unsupported if the depth association is absent after size/topology
  adjustment, or if the pre-registered depth contrast has a confidence interval
  compatible with no effect.
- H2 is unsupported if adding local transition error does not improve the
  pre-registered grouped-validation metric over the depth+topology model, or if
  the improvement interval includes zero.
- H3 is unsupported if adding topology does not improve over the depth+local
  model under the same rule.
- A null result is reported as a null result. It is not repaired by adding
  architecture components after seeing the test set.

"Predict" means out-of-sample prediction on graphs whose generator seeds were
never used for fitting or model selection. In-sample association is not enough.

## 3. Operational definitions

### Failure

The primary graph-level outcome is **exact task failure**: at least one node has
a wrong finite distance, a wrong reachability flag, or an invalid predecessor
certificate. A predecessor is valid when it is a true in-neighbour on a shortest
path; the full set is compared, not an arbitrary selected predecessor.

Secondary outcomes are normalized distance error, reachability F1, and
predecessor-set F1. Thresholds and any tolerance for floating-point distance
comparison must be frozen before confirmatory evaluation.

### Computational depth

For BFS, depth is the maximum finite unweighted distance from the source. For
Bellman-Ford, it is the number of productive synchronous relaxation rounds.
Executed steps include the terminal empty-frontier or no-change round and are
reported separately. The number of improved labels is not depth.

### Local transition error

At recurrent step t, the model is given its own state and the graph, and its
predicted next state is compared with the exact reference next state from the
same input state (teacher forcing). Per-graph summaries are mean and maximum
one-step error, plus late-step error. The exact transition is computed by the
reference implementation; it is not inferred from the final answer.

### Topology

Pre-registered, label-free descriptors: node and edge counts, density,
directedness, in/out-degree moments, degree assortativity where defined,
clustering, number of components, diameter or effective diameter, and source
eccentricity. Target-derived quantities are not topology features. All
descriptors and transformations must be fixed before model comparison.

## 4. Phase 0: completed infrastructure check

Phase 0 built a frozen 38-instance pilot across 11 families, validated exact
references against NetworkX, checked permutation equivariance of distances and
predecessor sets, and tested deterministic serialization. All seven gates
passed; see docs/PHASE0_RESULTS.md.

Phase 0 provides no neural evidence. It only shows that the reference and data
plumbing are fit for a carefully designed Phase 1.

## 5. Phase 1A: feasibility study (not authorized)

Purpose: establish that a parameter-bounded recurrent reasoner can be trained
reproducibly and that the proposed measurements are estimable. It is not a
confirmatory OOD test.

### Splits

Use only the reserved train and validation seeds (20261131 and 20261132). Do
not generate or open the OOD-test seed (20261133).

Proposed design, to be frozen with exact counts and generation parameters:

- Train on small graphs and short depths.
- Validate on disjoint generator seeds, including both larger graphs and longer
  depths, so that size and depth are not perfectly confounded.
- Keep at least four topology families represented in every cell.
- Reject exact duplicate structures and report all isomorphic groups before
  fitting. The Phase 0 greedy audit is not sufficient as a leakage proof.
- Determine the final sample size by a simulation-based power analysis using
  Phase 1A residual variance. Do not choose N after seeing the confirmatory
  effect.

A useful 2x2 design for later confirmatory work is: seen size/short depth,
seen size/long depth, larger size/short depth, larger size/long depth. This
separates depth from raw graph size.

### Models

Use established components, not a novel architecture:

- a recurrent message-passing GNN with tied recurrent steps;
- graph structure, source indicator, and previous node state as inputs;
- per-node distance and reachability heads, plus a predecessor-set head;
- hidden width and layers chosen to stay below 1,000,000 trainable parameters;
- parameter count measured, not estimated.

Baselines: feedforward GNN, a recurrence without algorithm-aligned targets, and
the analysis-only predictors below. No architecture search beyond the frozen
baseline set in Phase 1A.

### Analysis-only predictors

- size-only logistic/linear baseline;
- depth-only;
- depth + topology;
- depth + local transition error;
- depth + topology + local transition error;
- oracle reference ceiling.

Fit these with graph-grouped cross-validation. Compare out-of-sample log loss,
Brier score, AUC, calibration, and explained variance. Use bootstrap intervals
over graphs, not over nodes.

### Phase 1A stop conditions

- measured parameter count >= 1,000,000;
- any train/validation seed overlap or duplicate structure;
- non-reproducible data or metrics;
- excessive memory or wall time under the frozen budget;
- a model that cannot beat the trivial constant baseline on validation.

Failing a stop condition ends the feasibility attempt; it does not justify
changing the scientific question.

## 6. Phase 1B: confirmatory OOD study (not authorized)

Only after Phase 1A is reviewed and a new protocol is frozen:

1. Generate the OOD-test split once from the reserved seed.
2. Freeze model weights, analysis code, thresholds, and all comparisons.
3. Evaluate once. Do not tune on the test split.
4. Report every pre-registered outcome, including null and negative results.
5. Preserve the manifest, predictions, per-step diagnostics, and environment.

The confirmatory analysis tests H1-H3 with the pre-registered grouped
comparisons. Exploratory analyses are labelled separately and cannot rescue a
failed primary outcome.

## 7. Theory and mechanism work (later)

If the predictive decomposition holds, a separate theory step can ask why. A
candidate explanation is that depth controls error accumulation, local
transition error controls per-step bias, and topology controls how errors
propagate or cancel. That explanation is a hypothesis, not a result. No proof or
novelty claim is made here.

## 8. Compute and resource plan

- Phase 0: CPU only; completed within the frozen 120 s and 256 MiB traced-memory
  gates.
- Phase 1: CPU for data and analysis; GPU only for training, on the recorded
  RTX 4060 Laptop with 8 GB VRAM.
- Every model must have fewer than 1,000,000 trainable parameters and must be
  profiled for peak VRAM before a full run.
- No pretrained language models, external inference APIs, or unreviewed
  third-party training scripts.
- Record wall time, peak RAM, peak VRAM, device, package versions, and seeds.

## 9. Threats to validity

- Synthetic graph families may not represent real graphs.
- Depth, size, and topology can be confounded unless the design crosses them.
- A model's local transition error may be a consequence of the same failure it
  is meant to predict; temporal ordering and teacher forcing must be explicit.
- Greedy isomorphism audits can miss leakage.
- Node-level bootstrap intervals overstate precision; graph-level resampling is
  required.
- Multiple topologies and metrics increase false-positive risk; the primary
  outcome and comparisons must be frozen.
- Exact predecessor selection is not permutation-equivariant; certificates must
  be set-valued.
- A parameter cap can induce underfitting that is mistaken for an extrapolation
  limit.
- Phase 0's 38 graphs are too few for stable effect estimates.

## 10. Deliverables

- Frozen Phase 1 protocol with version and hash.
- Parameter-counted model and training code.
- Leakage-separated dataset manifests.
- Per-graph and per-step predictions.
- Machine-readable metrics, gates, environment, and failure log.
- A results document that separates engineering validation, exploratory
  analysis, and confirmatory evidence.
- A written GO/NO-GO recommendation for the next phase.

## 11. Non-goals

- No claim that GNNs cannot extrapolate.
- No claim that algorithmic alignment guarantees extrapolation.
- No claim of a new architecture, benchmark, or theorem.
- No training on the reserved OOD test split.
- No Phase 1 execution without explicit human authorization.
