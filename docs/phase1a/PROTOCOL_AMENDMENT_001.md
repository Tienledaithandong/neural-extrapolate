# Phase 1A Protocol Amendment PA-001

Status: adopted into protocol v0.2.0; **proposed-pending-execution-approval**.
Supersedes for scientific interpretation: protocol v0.1.0, SHA-256
`2761d59dc070d755aed19113a3bcdeb709308eda14b5af041bfb8d8a597df80a`.

This amendment records the seven findings from the Phase 1A scientific review.
It authorizes no dataset, training run, optimizer step, GPU workload, predictor
fit, or OOD access. It corrects the protocol and the implementation before any
confirmatory measurement exists.

## 1. Authorization after amendment

| Item | State |
|---|---|
| Planning | authorized |
| Protocol correction and CPU-only implementation | authorized under the conditional scientific GO |
| Human approval of execution | not recorded |
| Formal dataset generation | not authorized; 0 generated |
| Training runs | not authorized; 0 executed |
| Optimizer steps | 0 |
| GPU experiments | 0 |
| Failure-predictor fitting | not authorized |
| OOD accesses | 0 |

Implementation authorization is not execution authorization. A passing test,
a protocol hash, or a local commit is not execution authorization.

## 2. Finding resolution

### 1.1 MAX-REACH first reach recovers exact distance

Added **Proposition 1**: for a reachable node `v`, the first positive round of
the MAX-REACH trajectory equals the exact unweighted distance `d(s,v)`; for an
unreachable node the sentinel is `-1`. Proof: the reachability trajectory is
`0` before `d(s,v)` and `1` from `d(s,v)` onward, so the first positive round is
exactly the distance; conversely a first positive round at `k` implies a path of
length at most `k` and none of length at most `k-1`.

The terminal MAX state alone remains insufficient: it is one visited bit and
cannot distinguish distance 1 from distance 7. The first-reach readout is the
distance-bearing object. Both zero-parameter controls are retained: MAX-REACH
now checks trajectory, derived frontiers, first-reach values, and terminal
round; MIN-PLUS checks distances, frontiers, first-reach values, and terminal
round against `run_bfs`. `src/algorithms/controls.py` reports mismatches, and
any mismatch is a hard failure. No claim is made that an arbitrary GRU or the
64-wide learned model is expressive enough; the control is a restricted
architectural witness only.

### 1.2 Prediction representations are separated

Five representations are now distinct in the model, metrics, and protocol:

1. `raw_logit`: visited logit before threshold or correction;
2. `raw_thresholded`: `1[raw_logit > 0]`;
3. `monotonicity_corrected`: `previous_corrected OR raw_thresholded`;
4. `derived_frontier`: corrected visited minus previous corrected visited;
5. `auxiliary_frontier`: separate frontier-head threshold.

Every monotonicity intervention is recorded per node/round and summarized by
count and rate over eligible non-padding node-rounds. A corrected prediction
is never counted as a raw correct prediction. Gate mapping is explicit: G6
uses raw thresholded visited accuracy under oracle-conditioned inputs; G5 and
G7 use corrected autonomous graph-exact first reach; G4 uses raw logits for the
float tolerance and corrected hard states for mismatch counts; the auxiliary
frontier is diagnostic only and is never substituted into rollout.

### 1.3 Diagnostic renamed

`TF-sequence` is renamed **oracle-conditioned transition error with latent
carryover**. It conditions on the oracle observed state but carries the learned
hidden state, so it is not a pure local transition error and does not define a
Markovian model. A state-reset model is a different class and is not
implemented. Reports must use the full label and must not describe the result
as memoryless or as an oracle hidden-state intervention.

### 1.4 All seeds are gate-bearing

G5, G6, and G7 must each pass for seeds 42, 43, and 44 individually. Reports
include every per-seed value plus the across-seed mean and standard deviation.
There is no best-seed selection, no replacement seed, and no seed-level
exclusion. Every tiny and main run starts from a fresh initialization; no
checkpoint or optimizer state is inherited across seeds or stages. Checkpoint
selection is per seed on the 48 internal-tune graphs, using corrected
autonomous graph-exact first-reach, then raw-thresholded balanced visited
accuracy under oracle-conditioned inputs, then lower internal-tune loss.

### 1.5 Failure predictors renamed and scoped

| ID | Name | Availability |
|---|---|---|
| P0 | `P0_basic_structural` | observable basic structural baseline |
| P1 | `P1_oracle_depth` | oracle-assisted |
| P2 | `P2_observable_topology` | observable, deployable only |
| P3 | `P3_oracle_local_error` | oracle-assisted |
| P4 | `P4_combined_oracle_assisted` | mixed; not deployable |

P3 now summarizes the full oracle-conditioned transition error with latent
carryover and a separate monotonicity-correction rate; its identifier is
retained for continuity but it is not a pure local-error predictor.
Preprocessing (imputation and scaling) and model fitting happen inside each
training fold only. Every paired comparison uses identical eligible graph
groups, the same fold assignment, and the fixed intersection; no
predictor-specific row set or imputation is allowed. The three seeds are not
pooled as independent rows. The primary exploratory analysis uses pre-specified
seed 42 and reports seeds 43 and 44 descriptively. No predictor is fitted under
the current authorization (`fitting_authorized = false`).

### 1.6 Reproducibility levels separated

| Level | Claim | Evidence |
|---|---|---|
| 1. Dataset | byte-identical arrays and content hash on rebuild | builder test and manifest |
| 2. Checkpoint inference | same checkpoint/input gives identical hard states and logits within `1e-5` on CPU | deterministic roundtrip test |
| 3. Full training | complete provenance; replication requires a separate authorization | run manifests, no extra run claimed |

No additional training run is authorized or performed to claim level 3.

### 1.7 Project hypotheses preserved

Project H0-H3 are unchanged: H0 (no component adds beyond a size-only
baseline), H1 (depth predicts extrapolation failure), H2 (transition error adds
beyond depth/topology), H3 (observable topology adds beyond depth/transition
error). Phase 1A identifiers are separate: F0 trivial-baseline sanity, F1 tiny
learnability, F2 oracle-conditioned transition learnability, F3 autonomous IID
execution; D0-D3 are exploratory diagnostic associations. D2 uses the
latent-carryover diagnostic and is therefore not a pure H2 test. No Phase 1A
identifier confirms or replaces H0-H3.

## 3. Implementation changes

- Added exact MAX-REACH and MIN-PLUS controls and mismatch checks.
- Added the deterministic Phase 1A dataset builder with authorization, split,
  family, depth, duplicate, isomorphism, and tiny-quota audits.
- Added `BFS-MPNN-GRU-64`, exactly 42,498 trainable parameters, frozen
  Xavier/zero-bias initialization, explicit hard state, latent GRU state, and
  the five representations above.
- Added masked losses, graph-exact and transition metrics, graph-level
  bootstrap, and failure-closed training infrastructure.
- Added CPU tests for controls, model shapes/parameters/permutation/backward
  finiteness, metrics, dataset fixtures, and authorization refusal. No
  optimizer step is executed in the test suite.
- Added explicit early stopping: tiny stops at the first all-exact checkpoint
  or 5,000 steps; main stops after 10 stale evaluations or 20,000 steps.

## 4. What has not been done

Formal Phase 1A datasets generated: **0**. Training runs: **0**. Optimizer
steps: **0**. GPU experiments: **0**. OOD accesses: **0**. No IID validation
target has been opened for neural evaluation. No result or gate status is
claimed.

## 5. Effective protocol

`configs/phase1a/proposed_protocol.json`, version 0.2.0, status
`proposed-pending-execution-approval`. Its SHA-256 is recorded in
`docs/phase1a/PREREGISTRATION.md`; the hash is computed from the final file and
is not itself an authorization.