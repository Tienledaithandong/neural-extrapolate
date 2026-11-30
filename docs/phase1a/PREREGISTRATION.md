# Phase 1A Preregistration

Status: **proposed, pending human approval**.
Protocol: neural-extrapolate-phase1a, version 0.1.0.
Proposed protocol SHA-256:
`2761d59dc070d755aed19113a3bcdeb709308eda14b5af041bfb8d8a597df80a`.

This hash identifies the proposed configuration only. It is not an
authorization, a freeze, or evidence that any gate passed.

## 1. Authorization record

| Field | Value |
|---|---|
| Planning authorized | yes, by the Phase 1A planning instruction |
| Human approval of this packet | not recorded |
| Training authorized | no |
| GPU experiments authorized | no |
| OOD evaluation authorized | no |
| Authorized training runs | 0 |
| Authorized datasets | none generated |

A future approval must record the approver, date, protocol hash, authorized
stages, run count, and any amendments. An approval that names a different
hash does not authorize this protocol.

## 2. Phase 0 preservation

The following hashes are expected to remain unchanged:

| Artifact | SHA-256 |
|---|---|
| Phase 0 protocol | `049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569` |
| `inputs.npz` | `75bf96015aadac127f45fe007e8b839e0ebf1c7c10cb1e4b07891cfca14ae8e6` |
| `targets.npz` | `00e0a8d59e6e1a1e8cfb5d95647f5bf310820ff185a22fb363bd26b8f0a2c979` |
| `manifest.json` | `db794ad33a22149d18cb97da9e8dd8943c5fdd107a7991cdf5188d3afd009fdf` |
| `metrics.json` | `29de5bbbb3391c914353fd62f72cd0b3153cc2ded42f3e3bc4a7f02a27d0c1fc` |
| `run_manifest.json` | `ed2b14954ad9a5bddb2c32629ef39ca42c7ef1ae4844e61ea803cf35e274ac74` |

Dataset content hash:
`1e091f42f98f11dcf2bd9351d7364c8e70df9cc31dc106207eaacec964c2febf`.
Historical commits: `73c9bd42bd441b945229f4bb5739e322b679f989`,
`ad424d95332227e9ff8cd685c079a1261a54d507`,
`e8ff1c24ec11f09dcf4c752bcd26ac83dba4d8cd`,
`14835d259605a1e0f1f9f21287e3d5318c675934`.

If any expected value differs, Phase 1A stops. Historical evidence is not
rewritten or silently repaired.

## 3. Primary scientific question

Can a small recurrent message-passing neural network learn valid BFS
transitions and execute the learned algorithm autonomously on
in-distribution graphs?

BFS is the only primary task. Bellman-Ford neural training is deferred.
DFS, Dijkstra, and MST are out of scope.

## 4. Hypotheses and falsification

| ID | Hypothesis | Falsified if |
|---|---|---|
| H1A | The model can overfit the 12-graph tiny set | G5 fails for any seed |
| H1B | The model learns the local BFS transition given oracle state | G6 fails |
| H1C | The model executes BFS autonomously on untouched IID validation graphs | G7 fails |
| H1D | Graph-level failure is associated with depth, topology, or local error | Predictor analysis is inconclusive, or P4 does not improve on simpler sets |
| H0A | The baseline is no better than trivial all-unvisited, all-visited, or source-only behavior | The baseline beats all three trivial baselines on G6 and G7 |

The three trivial baselines are fixed: `all-unvisited` emits zero for every
non-source node at every round; `all-visited` emits one for every node at
every round; `source-only` emits one only at the source. The source is hard
visited at `t = 0` in all cases. No size-only node-state baseline is used;
size is tested only in the graph-level P0 failure predictor.

H0A is a sanity check, not a scientific contribution. H1A-H1C are
confirmatory for this protocol. H1D is exploratory. No hypothesis about OOD
extrapolation is tested.

## 5. Fixed design

| Component | Fixed choice |
|---|---|
| Architecture | one `BFS-MPNN-GRU-64` |
| Hidden dimension | 64 |
| Parameters | 42,498 analytical; runtime check required |
| Aggregation | MAX over incoming messages; empty -> zero |
| Update | shared GRU; input 67, hidden 64 |
| Rollout state | explicit visited/frontier/source; monotone visited |
| Optimizer | AdamW, lr 0.001, weight decay 0.01 |
| Precision | FP32 |
| Batch | 32 graphs |
| Seeds | 42, 43, 44 |
| Tiny steps | 5,000 per seed |
| Main steps | 20,000 per seed |
| Early stopping | main: patience 10 evaluations on internal tune; tiny: stop at first all-exact or 5,000 steps |
| Budget | <= 6 runs, <= 75,000 optimizer steps, <= 3 h training |
| GPU memory | < 6 GiB peak allocated |

Dataset: 12 tiny, 240 train (192 optimization + 48 internal tune), 120
untouched IID validation, 120 development diagnostic graphs. Train/validation
depth 1-8; diagnostic depth 9-16. Graph-grouped splits; exact duplicate and
isomorphism audits; no OOD generation. The internal tune split selects the
main-run checkpoint and diagnostic model seed; it is never a reported
endpoint. The tiny stage is evaluated every 500 steps on all 12 tiny graphs;
G5 records the first all-exact step and uses no internal tune split.

## 6. Primary and secondary endpoints

**Primary confirmatory endpoints**

1. G5: 12/12 tiny graphs exact for 3/3 seeds within 5,000 steps.
2. G6: TF-sequence balanced visited-state accuracy >= 0.98 on untouched IID
   validation.
3. G7: autonomous graph exact first-reach accuracy >= 0.90 on untouched IID
   validation.

**Secondary execution endpoints**

- frontier precision, recall, and F1;
- unreachable-node ever-false-positive rate;
- premature, delayed, and missed reach rates;
- first-error-step distribution;
- teacher-forced transition error;
- autonomous rollout error and final error;
- predicted convergence agreement;
- permutation hard-state mismatches and float error.

**Exploratory endpoint**

- graph-level P0-P4 failure-prediction comparison on the development
  diagnostic split, with the insufficient-variation rule.

## 7. Gate criteria

All gates must pass for a Phase 1A GO. G0 is a precondition.

| Gate | Pass criterion |
|---|---|
| G0 | Human approval recorded; training authorized; run count within budget |
| G1 | Six Phase 0 hashes and dataset content hash unchanged; commits present |
| G2 | MAX-REACH and MIN-PLUS controls match oracle on all Phase 1A dataset graphs, all splits; 0 mismatches |
| G3 | Runtime trainable parameters = 42,498 and < 1,000,000 |
| G4 | Up to 20 graphs per split (all 12 tiny); hard-state mismatch = 0; float logit error <= 1e-5 |
| G5 | 12/12 tiny graphs exact for 3/3 seeds within 5,000 steps |
| G6 | TF-sequence untouched-IID balanced visited-state accuracy >= 0.98; both classes present |
| G7 | Autonomous untouched-IID graph exact first-reach accuracy >= 0.90 |
| G8 | Peak CUDA allocated < 6 GiB; <= 30 min/run; <= 3 h total |
| G9 | Config, seeds, checkpoints, raw metrics, environment complete; same-seed exact on CPU or <= 1e-6 on GPU |
| G10 | No OOD seed use, file, target, or evaluation |

Thresholds are not to be changed after observing results. A failure is
reported as a failure.

## 8. Analysis rules

- Primary metrics use the IID validation split only after checkpoint freeze.
  That split is never used for early stopping, checkpoint or seed selection,
  feature selection, or threshold selection.
- Graph-level bootstrap intervals use 1,000 resamples over graphs.
- No node-level or timestep-level independent-sample claims.
- The failure predictor is fitted only after the model seed and checkpoint are
  selected on internal tune and the diagnostic split is opened.
- Predictor features P1/P3/P4 are labeled oracle-assisted.
- The predictor experiment is inconclusive if fewer than 10 failures or
  10 successes occur, prevalence is outside [0.10, 0.90], or the selected
  model has no failures.
- No predictor tuning against the diagnostic split or the OOD split.

## 9. Stop rules

1. G1 fails: stop before any dataset generation. G2 fails: stop before
   model training.
2. G3 parameter mismatch: stop before the first optimizer step.
3. G5 fails: stop before main training.
4. Resource ceiling exceeded: stop the run and report.
5. G6 or G7 fails: NO-GO for Phase 1B; no threshold tuning or extra seeds.
6. Any OOD access: stop and report a protocol violation.
7. Any code or protocol change after approval: new version and hash; the
   previous results remain attached to the old version.

## 10. Claim boundaries

- Phase 1A can establish in-distribution learnability and execution
  feasibility for one small model, if the gates pass.
- It cannot establish OOD extrapolation, depth generalization, causal
  failure mechanisms, or architecture superiority.
- The exact MAX/MIN-PLUS controls establish expressivity only for their
  restricted parameter-free class, not for the GRU model.
- No novelty claim is made.
- Passing G6/G7 is not evidence that the model learned a symbolic
  algorithm in the sense of exact program execution beyond the tested
  distribution.

## 11. Deviations

Any deviation must be recorded with date, reason, affected gate, and
whether it was made before or after observing results. Post-hoc deviations
are reported as exploratory and cannot rescue a failed confirmatory gate.

## 12. Approval block

| Field | Value |
|---|---|
| Approver | ____________________ |
| Date | ____________________ |
| Approved protocol hash | ____________________ |
| Authorized stages | ____________________ |
| Authorized runs | ____________________ |
| Notes | ____________________ |

Until this block is completed by the human researcher, Phase 1A remains
planning-only. The protocol hash alone does not constitute authorization.
