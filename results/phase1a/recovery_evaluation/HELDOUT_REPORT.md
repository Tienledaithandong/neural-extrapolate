# Phase 1A-R held-out recovery evaluation (v0.5.0)

## Scope and decision

This report evaluates the three frozen step-2500 recovery checkpoints on the untouched
120-graph `validation_iid` split. It does not train, replace checkpoints, select seeds,
fit a predictor, run diagnostics, generate D2/D3, access OOD data, or use a GPU.

**Recovery G6: PASS (3/3 seeds).** Each seed achieved pooled raw thresholded balanced
visited accuracy `1.000000` under `oracle_conditioned` inputs, with both classes present.

**Recovery G7: PASS (3/3 seeds).** Each seed achieved `120/120` monotonicity-corrected
autonomous graph-exact first-reach predictions (`1.000000`; threshold `>= 0.90`, i.e.
at least 108/120).

The original v0.4.1 G6/G7 remain **UNEVALUATED**. Recovery G6/G7 are met, but no campaign
completion is declared because other gates and milestones remain. The nominal split is
IID with global structural-disjointness constraints, not strict independent sampling;
these results support the registered held-out claim only, not OOD or causal claims.

## Frozen inputs

| Item | SHA-256 |
|---|---|
| Protocol `proposed_protocol_v0.5.0.json` | `ae33e35f986406478cc1614ca7f30e5fcb96aa0914d42119c3030ec4042eb9dc` |
| Authorization `phase1a_recovery_heldout_v0.5.0.json` | `c2501d13303c451fbbe5c4a2f266f03a4e2fd5eb33e45ebfc4bd1ce48cab9583` |
| Frozen metric definitions | `50aa786f6da64de26a28de332841fa0bd356c377bfa70d629dd01860f15853cb` |
| D1 content | `eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c` |
| D1 manifest file | `e3d68e69f78bca97891883477e459d10d42d89988b89f7f0c22a2004b1ebaf84` |
| D1 inputs / targets | `b77c60be...232e6` / `3f765165...7dcb` |
| Ordered 120 graph IDs | `bcb236d2f4df94ed5b72e876f10981a752504540584dd30ffb63ddcc4bb179e9` |

Source HEAD was `7d26c19aef4c7ecb3e854595a71764cca89bbf51`. The split contains
120 unique graphs: 13 directed, 107 undirected; 8-32 nodes; 35 graphs with at least
one unreachable node; 213 unreachable nodes and 1,760 reachable nodes in total.

## Per-seed primary results

| Seed | Experiment | Checkpoint SHA-256 (prefix) | G6 raw oracle balanced | G6 | G7 exact | G7 rate | G7 |
|---:|---|---|---:|---|---:|---:|---|
| 42 | R001 | `12d57434...` | 1.000000 | PASS | 120/120 | 1.000000 | PASS |
| 43 | R002 | `72aed54f...` | 1.000000 | PASS | 120/120 | 1.000000 | PASS |
| 44 | R003 | `e4e80da1...` | 1.000000 | PASS | 120/120 | 1.000000 | PASS |

G6 uses one balanced accuracy pooled over all 39,579 eligible node-rounds
(33,456 positive, 6,123 negative), not an average of per-graph scores. G7 requires
exact first-reach agreement for every node, including `never` for unreachable nodes,
with first reach truncated at each graph's `n_g`.

## Supplementary metrics

All three seeds produced the same endpoint values for the state, frontier, reachability,
and convergence endpoints:

| Metric | Value (each seed) |
|---|---:|
| Oracle-conditioned raw visited balanced / ordinary accuracy | 1.000000 / 1.000000 |
| Oracle-conditioned corrected visited balanced / ordinary accuracy | 1.000000 / 1.000000 |
| Autonomous raw visited balanced / ordinary accuracy | 1.000000 / 1.000000 |
| Autonomous corrected visited balanced / ordinary accuracy | 1.000000 / 1.000000 |
| Oracle derived / auxiliary frontier F1 | 1.000000 / 1.000000 |
| Autonomous derived / auxiliary frontier F1 | 1.000000 / 1.000000 |
| Oracle-conditioned transition mean balanced / Hamming error | 0.000000 / 0.000000 |
| Autonomous rollout graph-mean Hamming / final Hamming / normalized AUC | 0.000000 / 0.000000 / 0.000000 |
| Reachable first-reach errors: premature / delayed / missed / exact | 0 / 0 / 0 / 1,760 |
| Unreachable false positives: ever / final (of 213) | 0 / 0 |
| Monotonicity interventions: count / eligible node-rounds | 0 / 39,579 |
| Autonomous first-error graphs | 0 / 120 |
| Convergence agreement with oracle terminal step | 120/120 |

Frontier pooled counts were 1,640 true positives, zero false positives, zero false
negatives; 524 non-empty target rounds and 1,449 empty target rounds (all empty
frontiers predicted empty, and all 120 terminal frontiers empty).

Fixed weighted evaluation losses (descriptive, not gates) differed slightly by seed:

| Seed | Oracle total | Autonomous total |
||---:|---:|---:|
| 42 | 0.0006524706841446459 | 0.0006524706841446459 |
| 43 | 0.0006838603876531124 | 0.0006838603876531124 |
| 44 | 0.0006795765366405249 | 0.0006795765366405249 |

Positive weights were the fixed training-view weights (`visited=1.0`,
`frontier=23.155244225672092`), recorded from the frozen recovery analyses and not
refit on held-out data.

## Subgroup analysis

All subgroup endpoints were also 120/120 exact for every seed (no subgroup gate was
defined). Counts are included to prevent small groups from being overinterpreted.

| Family | Graphs | Exact per seed |
|---|---:|---:|
| barabasi_albert | 15 | 15/15 |
| cycle | 2 | 2/2 |
| directed_dag | 13 | 13/13 |
| disconnected | 16 | 16/16 |
| erdos_renyi | 16 | 16/16 |
| grid | 6 | 6/6 |
| isolated | 2 | 2/2 |
| path | 2 | 2/2 |
| tie | 13 | 13/13 |
| tree | 20 | 20/20 |
| watts_strogatz | 15 | 15/15 |

| Bin | Graphs | Exact per seed |
|---|---:|---:|
| Nodes 8-15 | 65 | 65/65 |
| Nodes 16-23 | 28 | 28/28 |
| Nodes 24-31 | 21 | 21/21 |
| Nodes 32 | 6 | 6/6 |
| BFS depth 1-2 | 18 | 18/18 |
| BFS depth 3-4 | 48 | 48/48 |
| BFS depth 5-6 | 37 | 37/37 |
| BFS depth 7-8 | 17 | 17/17 |
| Reachability 1.0 | 85 | 85/85 |
| Reachability 0.75-<1.0 | 6 | 6/6 |
| Reachability 0.5-<0.75 | 13 | 13/13 |
| Reachability <0.5 | 16 | 16/16 |
| Undirected | 107 | 107/107 |
| Directed | 13 | 13/13 |

## Failure analysis

No held-out graph failed for any seed. Consequently there are no multi-seed failures,
no one-seed-only failures, and no oracle-corrected-exact/autonomous-failed graphs.
All 120 graphs passed all three seeds. There were also no oracle raw or oracle
corrected graph errors and no state, reach, frontier, unreachable, or monotonicity
errors at the aggregate level.

Because both oracle-conditioned and autonomous endpoints were exact everywhere, this
split supplies no graph-level evidence of rollout error accumulation. That is a
statement about this 120-graph evaluation, not evidence that accumulation cannot occur
on other distributions or longer graphs.

## Execution and resources

| Seed | Forward seconds | Total seconds | Peak observed RSS |
|---:|---:|---:|---:|
| 42 | 0.295229 | 0.630822 | 567,230,464 B |
| 43 | 0.288153 | 0.646898 | 566,751,232 B |
| 44 | 0.307570 | 0.659152 | 567,234,560 B |

CPU FP32; 8 intra-op and 8 inter-op math threads; `CUDA_VISIBLE_DEVICES=-1`;
`torch.cuda.is_available() == False`; 42,498 parameters; model eval mode;
`torch.no_grad()`; zero gradients retained and zero optimizer steps. Parameter and
optimizer digests were unchanged across evaluation, and checkpoint bytes were unchanged.

## Failed engineering attempt (preserved)

R001 attempt 1 performed its forward pass but failed during evidence assembly because
of an intervention-mask shape bug, before any metric was observed or written. It is
recorded in `failed_attempts.json`; no result file or array file was produced. The
mask was corrected and attempt 2 is the sole primary R001 evidence. No checkpoint,
seed, threshold, or split choice used attempt 1.

Accounting impact: 360 successful primary checkpoint-graph evaluations and 120
additional forward passes in the failed attempt, i.e. 480 total physical
checkpoint-graph forward passes. The 360 primary budget is met; the extra 120 passes
are disclosed rather than hidden. R002 and R003 each had one successful evaluation.

## Verification

- `pytest`: 115 passed.
- Ruff on all new evaluation scripts: pass. Repository-wide Ruff still reports seven
  pre-existing findings in `results/phase1a/recovery_preparation/launch/`, which were
  not modified.
- Mypy (`src`, `experiments`, `tests`): 49 files, no issues. Mypy on all five new
  evaluation scripts: no issues.
- Each seed result matched the registered canonical evaluator's G6 and G7 values from
  the same single forward pass; the capture wrapper did not alter model computation.
- No training launch, optimizer step, GPU use, OOD access, diagnostic evaluation, or
  D2/D3 generation occurred.

## Counters and artifacts

Cumulative training launches 8; new training launches 0; new optimizer steps 0;
accepted formal graphs 372; recovery checkpoints evaluated 3; unique held-out graphs
120; primary checkpoint-graph evaluations 360 (480 physical passes including the
preserved failed attempt); GPU experiments 0; D2/D3 generations 0; diagnostic
evaluations 0; OOD accesses 0.

Machine-readable evidence: `heldout_summary.json`, `failure_analysis.json`,
`evaluation_r001.json` through `evaluation_r003.json`, `per_graph_r001.npz` through
`per_graph_r003.npz`, and `evidence_manifest.json`.