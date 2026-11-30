# Phase 1A Research Plan

Status: proposed planning packet; pending human approval.
Primary task: BFS. Neural Bellman-Ford is deferred.
Authorized now: planning and documentation. Authorized training runs: 0.

This document is the entry point for the Phase 1A packet. Detailed
specifications are in the companion files:

- `MATHEMATICAL_FOUNDATION.md`
- `BASELINE_SPECIFICATION.md`
- `DATA_PROTOCOL.md`
- `EVALUATION_PROTOCOL.md`
- `FAILURE_PREDICTION_PROTOCOL.md`
- `COMPUTE_BUDGET.md`
- `PREREGISTRATION.md`
- `../../configs/phase1a/proposed_protocol.json`

## 1. Phase 0 evidence audit

The Phase 0 artifacts were independently hashed and read on 2026-11-30.

| Artifact | SHA-256 |
|---|---|
| `configs/phase0_protocol.json` | `049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569` |
| `results/phase0/pilot/inputs.npz` | `75bf96015aadac127f45fe007e8b839e0ebf1c7c10cb1e4b07891cfca14ae8e6` |
| `results/phase0/pilot/targets.npz` | `00e0a8d59e6e1a1e8cfb5d95647f5bf310820ff185a22fb363bd26b8f0a2c979` |
| `results/phase0/pilot/manifest.json` | `db794ad33a22149d18cb97da9e8dd8943c5fdd107a7991cdf5188d3afd009fdf` |
| `results/phase0/pilot/metrics.json` | `29de5bbbb3391c914353fd62f72cd0b3153cc2ded42f3e3bc4a7f02a27d0c1fc` |
| `results/phase0/pilot/run_manifest.json` | `ed2b14954ad9a5bddb2c32629ef39ca42c7ef1ae4844e61ea803cf35e274ac74` |

Dataset content hash:
`1e091f42f98f11dcf2bd9351d7364c8e70df9cc31dc106207eaacec964c2febf`.

Historical commits exist: `73c9bd4`, `ad424d9`, `e8ff1c2`, `14835d2`.
The formal run manifest records `source_commit = 73c9bd4`, status `pass`,
and `source_worktree_dirty = false`. The metrics report all seven frozen
gates passed, 38 instances, 1,267 nodes, 4,050 arcs, 76 algorithm
executions, 0 mismatches, 1.875969 s wall time, 3,813,275 bytes traced
peak, and `torch_imported = false`.

**Audit result: no Phase 0 artifact inconsistency found.** The hashes,
counts, gate booleans, source commit, and claim-boundary fields agree with
the published result. The earlier Markdown correction from `10 families`
to `11 families` occurred before the formal run, left the frozen JSON
unchanged, and did not alter the protocol hash; it is documented and is not
an artifact mismatch.

Two audit qualifications matter for Phase 1A:

1. Phase 0 establishes symbolic correctness and reproducibility of the
   oracle and pilot pipeline. It establishes nothing about neural
   learnability or extrapolation.
2. Phase 0 reserves master seeds, not contiguous seed ranges. Phase 1A
   therefore uses domain-separated seed derivation rather than inventing
   overlapping numeric ranges.

## 2. Scientific objective

The first question is not whether a GNN generalizes well. It is:

**Can a small recurrent message-passing neural network learn valid BFS
transitions and execute the learned algorithm autonomously on
in-distribution graphs?**

A model that cannot fit BFS on its training distribution cannot provide
meaningful evidence about extrapolation. Phase 1A is therefore a
learnability and execution-feasibility study, not an OOD study.

BFS is primary because its state is binary, its transition is local, and it
has a clean exact message-passing control. Bellman-Ford remains a validated
symbolic oracle and a later neural task.

## 3. Design audit: ambiguities, leakage, and confounds

### 3.1 Reachability is not distance

The brief's recurrence

```text
r_v(t+1) = max(r_v(t), max_{u in N^-(v)} r_u(t))
```

is a correct reachability kernel, but it does not encode distance or
first-reach time. A MAX-only control cannot validate distance claims. Phase
1A adds a zero-parameter MIN-PLUS control for distances and first-reach
times. The learned baseline predicts visited/frontier and derives
first-reach from the first visited round.

### 3.2 Hidden state has no oracle

A GRU hidden vector has no ground-truth intermediate value. Injecting the
true visited mask into the input of an arbitrary GRU does not create an
oracle hidden state. Phase 1A therefore:

- exposes the algorithmic state `[visited, frontier, source]` explicitly;
- labels teacher forcing as `oracle-state input, latent carryover`;
- prohibits describing it as an oracle hidden-state intervention;
- lists an explicit-state Markovian model as a separate, untrained
  diagnostic control.

### 3.3 Graph-level claims need graph-level samples

Nodes and timesteps are not independent. The failure-prediction analysis
uses one row per graph, graph-grouped folds, and graph-level bootstrap
intervals. It does not split nodes or timesteps randomly.

### 3.4 Oracle-assisted predictors are not deployable

Exact BFS depth and local transition error require oracle execution. They
are labeled oracle-assisted. P4 is not a deployable warning system. P2
topology is observable, but it is not assumed to be sufficient.

### 3.5 The two accuracy gates are not equivalent

`98%` balanced node-state accuracy does not imply `90%` graph-exact
first-reach accuracy. Exact-per-graph is the binding constraint: one wrong
node fails the graph. The thresholds are proposed, not calibrated, and may
not be jointly achievable. They must not be lowered after seeing results.

### 3.6 Unreachable states and frontier semantics

Unreachable nodes have distance `inf`, visited `0`, first-reach `-1`/never,
and an empty valid-predecessor set. The initial frontier is the source at
`t = 0`. The terminal no-change round is executed and recorded. Final
reachability alone is insufficient because it hides premature and delayed
reach.

### 3.7 Predecessor ties are out of scope

Phase 1A does not decode predecessors. A single selected predecessor is not
permutation-equivariant under ties. Phase 0 set-valued certificates remain
the symbolic reference; any future predecessor head must be set-valued.

### 3.8 Directedness and source placement are confounds

Directed DAGs, disconnected graphs, and source position change reachable
fraction and depth. The evaluation reports family, directedness, depth, and
reachable-fraction breakdowns. It does not pool all graphs into one
unqualified number.

### 3.9 Rollout budget must not reveal oracle depth

`T_max = n_g` is a structural bound. The model is not given the oracle
depth, terminal round, or target state. The diagnostic split is opened only
after model selection on internal tune.

### 3.10 Literature overlap

The Phase 0 review records five accessed abstracts: arXiv `1910.10593`
(neural algorithmic reasoning), `1905.13211` (algorithmic alignment),
`2205.15659` (CLRS benchmark), `2309.12253` (SALSA-CLRS), and `2503.19173`
(shortest-path GNN extrapolation). The last is a counterpoint: it reports
conditions under which shortest-path GNNs extrapolate. Phase 1A therefore
makes no unconditional claim that GNNs cannot extrapolate. No novelty claim
is made for exact max message passing, BFS, or the baseline.

## 4. Evidence, assumptions, hypotheses, experiments

| Class | Content |
|---|---|
| Established evidence | Phase 0 symbolic BFS/Bellman-Ford exactness and determinism on 38 pilot graphs; the mathematical equivalence of the max recurrence and reachability |
| Established mathematical control (to be verified) | A zero-parameter MAX-REACH MPNN represents the BFS reachability kernel; a MIN-PLUS control represents distances |
| Assumptions | In-distribution graphs with n <= 32 and depth 1-8 are a meaningful first learnability regime; a 240-graph training pool is enough for a first signal; a 64-wide GRU is a reasonable baseline |
| Hypotheses | H1A tiny-set learnability; H1B local transition learning; H1C autonomous IID execution; H1D exploratory failure association with depth/topology/local error |
| Proposed experiments | Exact controls; tiny overfit; main training; IID validation; permutation checks; diagnostic failure prediction |
| Not tested | OOD extrapolation, depth generalization, Bellman-Ford learning, causal failure mechanisms, architecture superiority |

## 5. Experiments

| Experiment | Question | Primary measurement |
|---|---|---|
| Exact controls | Do MAX-REACH and MIN-PLUS match the oracle? | 0 mismatches |
| A: one-step | Can the model learn the local transition given oracle state? | TF-sequence balanced error |
| B: rollout | Can it execute autonomously from the initial state? | graph exact first-reach, BA, frontier F1 |
| C: failure prediction | Are failures associated with depth, topology, or local error? | graph-level log loss / Brier / AUC |

Experiment A and B use the same trained model. Experiment A is not a
separate oracle-hidden model. Experiment C is exploratory and may be
inconclusive.

## 6. Dataset and evaluation summary

The dataset is 12 tiny, 240 train (192 optimization + 48 internal tune), 120
untouched IID validation, and 120 development diagnostic graphs.
Train/validation use depth 1-8; the diagnostic split uses depth 9-16. The OOD
master seed 20261133 is never used.

Internal tune selects the early-stopping checkpoint and the diagnostic model
seed. Primary gates use untouched IID validation after checkpoint freeze. The
diagnostic split is opened only after that selection is recorded. Metrics include TF-sequence balanced visited
accuracy, autonomous balanced visited accuracy, frontier F1, graph exact
first-reach, unreachable false-positive rate,
premature/delayed/missed reach, first-error step, and permutation error.

## 7. Proposed gates

| Gate | Requirement |
|---|---|
| G0 Authorization | Human approval recorded; training explicitly authorized |
| G1 Phase 0 integrity | All six Phase 0 hashes and dataset content hash unchanged; historical commits present |
| G2 Expressivity control | MAX-REACH and MIN-PLUS match the oracle on all Phase 1A dataset graphs, all splits; 0 mismatches |
| G3 Model validity | Runtime trainable parameter count equals 42,498 and is < 1,000,000 |
| G4 Equivariance | Up to 20 graphs per split (all 12 tiny); hard-state mismatch 0; max float logit error <= 1e-5 |
| G5 Learnability | 12/12 tiny graphs exact for 3/3 seeds within 5,000 steps |
| G6 IID transition | TF-sequence balanced visited-state accuracy >= 0.98 on untouched IID validation; both classes present |
| G7 IID rollout | Autonomous graph exact first-reach accuracy >= 0.90 on untouched IID validation |
| G8 Resources | Peak CUDA allocated < 6 GiB; <= 30 min per run; <= 3 h total |
| G9 Reproducibility | Config, seeds, checkpoints, raw metrics, environment; same-seed rerun exact on CPU or <= 1e-6 on GPU |
| G10 Isolation | No OOD seed use, file, target, or evaluation; assertion passes |

G5 is checked every 500 steps on all 12 tiny graphs; it uses the first
all-exact checkpoint per seed, or fails at 5,000 steps.

### 7.1 Threshold review

The `98%` balanced-state threshold is plausible for a small in-distribution
task but is not guaranteed. The `90%` graph-exact threshold is stricter than
it looks: with 32 nodes, a model with 99% per-node first-reach accuracy can
still fail many graphs. Treating G7 as the binding gate is deliberate.

Both thresholds are proposed starting points. They are not calibrated by a
pilot in this planning task. If they are jointly unattainable, the result is
NO-GO for Phase 1B or a new protocol, not a post-hoc threshold reduction.

## 8. Failure prediction summary

P0 size, P1 depth, P2 topology, P3 local error, and P4 combined are compared
on graph-level autonomous failure and normalized error. P1/P3/P4 are
oracle-assisted. The primary analysis uses the development diagnostic split
with five graph-grouped folds and fixed regularization. If failures are too
rare or too common, the experiment is inconclusive; failures are not
manufactured. The checkpoint and seed are fixed on internal tune before the
diagnostic split is opened; IID validation is not used for selection.

## 9. Compute summary

One architecture, 64 hidden units, 42,498 parameters, three seeds, six runs,
75,000 optimizer steps maximum, 6 GiB CUDA ceiling, 3 hours total training.
No Optuna, mixed precision, distributed training, extra seeds, or OOD.

## 10. Scientific risks

1. **Binding exactness threshold.** G7 may fail even with strong node
   accuracy. This is a scientifically meaningful negative result, not a
   reason to weaken the gate.
2. **Small sample.** 120 validation graphs give wide graph-level intervals.
   Exact rates near 90% need careful uncertainty reporting.
3. **Monotonic decoding bias.** The monotonic visited rule is a strong
   algorithmic prior. It may make learning easier and limits claims about
   unconstrained recurrent models.
4. **Explicit-state shortcut.** The model may learn to copy the state rather
   than a depth-general transition. Phase 1A cannot distinguish these.
5. **Latent-state unobservability.** Teacher forcing cannot isolate the GRU
   hidden state.
6. **Diagnostic split shift.** Depth 9-16 is near-OOD. Failure associations
   there may not transfer to the reserved OOD test.
7. **Confounded topology.** Family, size, density, depth, and source
   placement covary. Predictor associations are not causal.
8. **Small model capacity.** A 42k-parameter model may fail for capacity
   reasons unrelated to algorithmic learnability.
9. **No predecessor evaluation.** Phase 1A does not test tie-sensitive
   predecessor learning.
10. **No depth extrapolation.** Success at depth <= 8 says nothing about
    depth 9+ or the reserved OOD split.

## 11. Decision

**GO recommendation for Phase 1A implementation, subject to human approval
of this packet.** This means permission to implement the dataset builder,
exact controls, model, tests, and dry-run checks, not permission to train.

**NO-GO for training, GPU experiments, and OOD evaluation until a separate
explicit authorization records the approved protocol hash.**

The first training command must not run from this planning commit. The
implementation must pass dry-run checks and parameter/control tests first.

## 12. Exact next commands proposed for later authorization

After implementation and approval, the first non-training execution is:

```text
python experiments/phase1a/build_dataset.py \
  --config configs/phase1a/proposed_protocol.json \
  --output data/phase1a/v0
```

After dataset audit and exact-control checks pass, the first training
command is:

```text
python experiments/phase1a/run_training.py \
  --config configs/phase1a/proposed_protocol.json \
  --stage tiny-overfit \
  --seed 42 \
  --device cuda \
  --output results/phase1a/tiny-seed42
```

These commands do not exist yet. They are proposed interfaces, not
authorization, and must not be represented as executed.
