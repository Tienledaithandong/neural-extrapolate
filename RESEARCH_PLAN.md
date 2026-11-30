# Research Plan

Status: Phase 0 complete with a mechanical GO for Phase 1 planning.
Phase 1A received a conditional scientific GO for protocol correction and
CPU-only implementation/verification. Its implementation packet is proposed
and pending execution approval. No formal Phase 1A dataset, training run,
optimizer step, GPU experiment, predictor fit, or OOD evaluation is authorized.
This document is a plan, not a result.

## 1. Question

Can the extrapolation failures of recurrent graph neural algorithmic
reasoners be predicted by separating:

1. **computational depth** - how many synchronous algorithm rounds an
   instance requires;
2. **local transition error** - how often the model's one-step update
   disagrees with the exact reference transition under a stated observation
   regime;
3. **graph topology** - size, degree structure, connectivity, clustering,
   and related observable descriptors?

The long-run target is prediction and decomposition, not a benchmark score.
"Failure" must be defined before seeing confirmatory outcomes.

Phase 1A is narrower: it asks whether one small BFS model can learn and
execute the algorithm in-distribution. It cannot test the full H1-H3
decomposition, which remains a later confirmatory question.

## 2. Status and authorization

| Item | Status |
|---|---|
| Phase 0 | complete; 7/7 frozen gates passed; human acceptance pending |
| Phase 1A planning | this packet; proposed |
| Phase 1A implementation | authorized: CPU-only conditional GO |
| Phase 1A formal dataset generation | not authorized |
| Phase 1A training / GPU | not authorized |
| Phase 1B OOD evaluation | not authorized |

Phase 0 established symbolic correctness and reproducibility only. It did
not test a neural model. A protocol hash, a passing documentation check, or
a clean planning commit is not human authorization.

## 3. Hypotheses and falsification

### 3.1 Project hypotheses (not tested by Phase 1A)

- **H1 (depth).** After controlling for graph size and observable topology,
  instances that require more synchronous rounds have higher failure rates
  and larger errors.
- **H2 (local transition error).** Transition error adds out-of-sample
  predictive information about graph-level failure beyond depth and topology.
  Phase 1A can only probe the oracle-conditioned version with latent
  carryover, which is not a pure local-error measure.
- **H3 (topology).** Observable topology descriptors add out-of-sample
  predictive information beyond depth and local transition error.
- **H0 (null).** None of the three components adds information beyond a
  size-only baseline.

These remain project-level hypotheses. Phase 1A does not have the sample
design, OOD split, or confirmatory analysis needed to test them.

### 3.2 Phase 1A hypotheses

Phase 1A uses separate feasibility identifiers; historical `H1A-H1D` names
are aliases only and do not replace project H0-H3.

- **F0 (alias H0A; trivial-baseline sanity).** The trained baseline beats
  all-unvisited, all-visited, and source-only behavior.
- **F1 (alias H1A; tiny learnability).** The model can fit the 12-graph tiny set.
- **F2 (alias H1B; oracle-conditioned transition).** The model learns the
  next-state transition under oracle-conditioned inputs with latent carryover.
- **F3 (alias H1C; autonomous execution).** The model executes BFS
  autonomously on IID validation with high graph-exact first-reach accuracy.
- **D1-D3 (alias H1D; exploratory failure association).** Graph-level failure
  is associated with depth, oracle-conditioned transition error, or topology.

Falsification: F1 fails if G5 fails for any seed; F2 fails if G6 fails for any
seed; F3 fails if G7 fails for any seed; D1-D3 are exploratory and are not a
gate. A failed gate is reported, not repaired by changing thresholds or
adding runs.

## 4. Operational definitions

### 4.1 Failure in Phase 1A

A graph fails if autonomous first-reach times differ from the BFS oracle
for at least one node, including an unreachable node that is ever predicted
reached. Predecessor certificates are not predicted in Phase 1A and are not
part of this failure definition. Phase 1B may add set-valued predecessor
evaluation under a new protocol.

### 4.2 Computational depth

For BFS, depth is the maximum finite unweighted distance from the source.
For Bellman-Ford, it is the number of productive synchronous relaxation
rounds. Executed steps include the terminal no-change round and are
reported separately. The number of improved labels is not depth.

### 4.3 Local transition error

Phase 1A measures the **oracle-conditioned transition error with latent
carryover**: the model receives the oracle observed state at each round but
carries its own latent hidden state. This is not an oracle hidden-state
intervention, not a pure local one-step error, and not a Markovian model. The
model's own-state one-step error is a separate question; a state-reset
diagnostic is explicitly not implemented.

### 4.4 Topology

Phase 1A P2 uses only descriptors computable without running BFS: node and
arc counts, density, degree moments, weak components, clustering,
directedness, and source out-degree. Diameter, eccentricity, reachable
fraction, and oracle distance are forbidden because they encode the target.
The older plan's broader descriptor list is deferred to a protocol where
those quantities are not target leakage.

## 5. Phase 0: completed infrastructure check

Phase 0 built a frozen 38-instance pilot across 11 families, validated exact
references against NetworkX, checked permutation equivariance of distances
and predecessor sets, and tested deterministic serialization. All seven
gates passed at source commit `73c9bd4`; see `docs/PHASE0_RESULTS.md`.

Phase 0 provides no neural evidence. It only shows that the reference and
data plumbing are fit for a carefully designed Phase 1.

## 6. Phase 1A: proposed feasibility study

Full specifications are in `docs/phase1a/PHASE1A_RESEARCH_PLAN.md` and its
companion files. This section is a summary.

### 6.1 Dataset

| Split | Graphs | Nodes | Depth | Role |
|---|---:|---:|---:|---|
| Tiny | 12 | 4-8 | 1-4, one depth-0 exception | G5 only |
| Train pool | 240 | 8-32 | 1-8 | 192 optimization + 48 internal tune |
| IID validation | 120 | 8-32 | 1-8 | untouched G6/G7 only |
| Development diagnostic | 120 | 8-32 | 9-16 | exploratory failure prediction |

Total 492 graphs. Only master seeds 20261131 and 20261132 are used; the
reserved OOD master seed 20261133 remains ungenerated. Exact duplicate and
isomorphism audits are global across all splits.

### 6.2 Model

One `BFS-MPNN-GRU-64`: 3 node inputs, 64 hidden units, a shared 128-64-64
message MLP, MAX incoming aggregation, and a shared GRU with input 67 and
hidden 64. The model has an explicit `visited/frontier/source` state and a
monotone visited rollout. It has 42,498 analytical trainable parameters,
under the 1,000,000 cap. No distance head, predecessor head, attention,
positional encoding, or architecture search.

### 6.3 Exact controls

MAX-REACH is a zero-parameter control for the reachability kernel. MIN-PLUS
is the zero-parameter control for distance and first-reach time. Both are
checked against the oracle on every Phase 1A dataset graph. These controls
establish expressivity of restricted exact message-passing classes, not of
the trained GRU.

### 6.4 Training

Teacher-forced sequence training with oracle-state input and latent
carryover. AdamW, FP32, batch 32 graphs, lr 0.001, weight decay 0.01,
gradient clip 1.0. Three seeds (42, 43, 44). 5,000 tiny steps and 20,000
main steps per seed, early stopping patience 10 evaluations on a 48-graph
internal tune split. The 120-graph IID validation split is untouched until
checkpoint freeze. Six runs and 75,000 optimizer steps maximum. No scheduled
sampling, mixed precision, Optuna, extra seeds, or distributed training.

### 6.5 Gates

G1 Phase 0 integrity; G2 exact controls; G3 parameter count; G4 permutation
equivariance; G5 12/12 tiny exact for each of seeds 42, 43, and 44; G6 raw
thresholded oracle-conditioned balanced visited accuracy >= 0.98 on untouched
IID validation; G7 autonomous graph-exact first-reach >= 0.90 on untouched IID
validation;
G8 resource ceilings; G9 reproducibility; G10 OOD isolation. G0 requires
recorded human approval before any execution.

The 98% and 90% thresholds are proposed, not calibrated. G7 is the binding
constraint: one wrong node fails a graph. Thresholds must not be lowered
after observing results.

### 6.6 Failure prediction

P0 size, P1 oracle depth, P2 observable topology, P3 oracle-assisted local
transition error, and P4 combined are compared on graph-level autonomous
failure with five graph-grouped folds. P1/P3/P4 are not deployable. The
experiment is inconclusive if failures or successes are too rare; failures
are not manufactured.

### 6.7 Compute

One architecture, three seeds, six runs, 75,000 optimizer steps maximum,
< 6 GiB peak CUDA allocated, <= 30 minutes per run, <= 3 hours total. The
RTX 4060 Laptop has 8 GiB; the ceiling leaves headroom. No run is currently
authorized.

## 7. Phase 1B: confirmatory OOD study (not authorized)

Only after Phase 1A is reviewed and a new protocol is frozen:

1. Generate the OOD-test split once from the reserved seed.
2. Freeze model weights, analysis code, thresholds, and comparisons.
3. Evaluate once. Do not tune on the test split.
4. Report every pre-registered outcome, including null and negative results.
5. Preserve manifests, predictions, per-step diagnostics, and environment.

The confirmatory analysis tests H1-H3 with pre-registered grouped
comparisons. Exploratory analyses are labelled separately and cannot rescue
a failed primary outcome.

## 8. Theory and mechanism work (later)

If a predictive decomposition holds, a separate theory step can ask why. A
candidate explanation is that depth controls error accumulation, local
transition error controls per-step bias, and topology controls how errors
propagate or cancel. That explanation is a hypothesis, not a result. No proof
or novelty claim is made here.

## 9. Compute and resource plan

- Phase 0: CPU only; completed within the frozen 120 s and 256 MiB
  traced-memory gates.
- Phase 1A planning: CPU only; no training.
- Phase 1A execution, if approved: CPU for data and analysis; GPU only for
  training on the RTX 4060 Laptop with 8 GiB VRAM.
- Every model must have fewer than 1,000,000 trainable parameters and must be
  profiled for peak VRAM before a full run.
- No pretrained language models, external inference APIs, or unreviewed
  third-party training scripts.
- Record wall time, peak RAM, peak VRAM, device, package versions, and seeds.

## 10. Threats to validity

- Synthetic graph families may not represent real graphs.
- Depth, size, and topology are confounded in Phase 1A; the diagnostic split
  changes depth and size together.
- The monotone visited rule and explicit state are strong priors; success may
  not transfer to unconstrained recurrent models.
- Local transition error under oracle-state input may not predict autonomous
  failure.
- The 98%/90% gates are not calibrated; G7 may be unattainable.
- Greedy or incomplete isomorphism audits can miss leakage; the Phase 1A
  audit must be exhaustive within its stated method.
- Node-level bootstrap intervals overstate precision; graph-level resampling
  is required.
- Multiple metrics increase false-positive risk; the primary gates must be
  frozen.
- A parameter cap can induce underfitting that is mistaken for an
  extrapolation limit.
- Phase 0's 38 graphs are too few for stable effect estimates.

## 11. Deliverables

- This Phase 1A planning packet, with a proposed protocol hash.
- If separately authorized: a parameter-counted model, dataset manifests,
  per-graph predictions, machine-readable metrics, and a results document.
- A written GO/NO-GO recommendation for Phase 1B.

## 12. Non-goals

- No claim that GNNs cannot extrapolate.
- No claim that algorithmic alignment guarantees extrapolation.
- No claim of a new architecture, benchmark, or theorem.
- No training on the reserved OOD test split.
- No Phase 1A execution without explicit human authorization.
