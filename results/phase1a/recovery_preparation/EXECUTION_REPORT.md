# Phase 1A-R Recovery Execution Report

Status: **EXECUTION COMPLETE (3/3)**. Neural evidence below is **training-view only**; it is not a G6/G7 or held-out result.

| Field | Value |
|---|---|
| Campaign | Phase 1A-R fixed-budget recovery |
| Authorized source HEAD | `74391667a752f08b8a54cc645f46f77d4db05009` |
| Implementation commit | `331e87b81377d873f21a5e93b3b91f7f67115072` |
| Protocol | `configs/phase1a/proposed_protocol_v0.5.0.json`; SHA-256 `ae33e35f986406478cc1614ca7f30e5fcb96aa0914d42119c3030ec4042eb9dc` |
| Runs | R001 seed 42; R002 seed 43; R003 seed 44 |
| Budget | 3 launches, 2,500 steps each, 1,800 s each, 8 CPU math threads, CPU FP32 |
| Evidence manifest | `results/phase1a/recovery_preparation/execution_manifest.json` |

## 1. Run status

| Run | Seed | Task | Exit | Steps | Checkpoint | Runtime (s) | Peak working set (B) | Status |
|---|---:|---|---:|---:|---|---:|---:|---|
| R001 | 42 | `NeuralExtrapolate-R001-recovery-20261201` | 0* | 2,500 | step 2,500 | 424.6 wall / 418.2 training | 869,105,664 | COMPLETED |
| R002 | 43 | `NeuralExtrapolate-R002-recovery-20261201` | 0 | 2,500 | step 2,500 | 384.2 wall / 378.3 training | 836,505,600 | COMPLETED |
| R003 | 44 | `NeuralExtrapolate-R003-recovery-20261201` | 0 | 2,500 | step 2,500 | 382.3 wall / 376.4 training | 862,740,480 | COMPLETED |

\* R001's PowerShell wrapper recorded a null `ExitCode`; the native Task Scheduler `LastTaskResult` was 0, its stdout reported `steps=2500` and `checkpoint_step=2500`, and the completed manifest/checkpoint were verified. The original null is preserved; `command_run.json` records `wrapper_exit_code: null`, `exit_code: 0`, and the source. R002/R003 wrappers captured exit code 0 directly. All three tasks ended `Ready`, `LastTaskResult=0`, with zero triggers, no retries, and no resumes.

## 2. Campaign completion and counters

| Counter | Value |
|---|---:|
| Historical launches | 5 |
| Historical confirmed optimizer steps | 12,500 |
| Historical upper bound | 13,500 |
| New recovery launches (measured max 3) | 3 |
| New recovery confirmed steps (measured max 7,500) | 7,500 |
| Cumulative launches | 8 |
| Cumulative confirmed optimizer steps | 20,000 |
| Cumulative supported upper bound | 21,000 |
| Accepted formal graph instances | 372 |
| Formal neural IID evaluations | 0 |
| Formal neural diagnostic evaluations | 0 |
| GPU experiments | 0 |
| D2/D3 generations | 0 |
| OOD accesses | 0 |

Execution completion is distinct from neural performance. The recovery campaign completed mechanically; the original and recovery G6/G7 gates remain **UNEVALUATED**.

## 3. Three-seed comparison (training view)

All values below are CPU FP32 inference at the final step-2,500 checkpoint, without any optimizer step. `Exact` is autonomous graph-exact first reach. `Raw`/`Corrected` are balanced visited accuracy; `Oracle` uses oracle-conditioned transitions with latent carryover. `P/D/M` is premature/delayed/missed; `Unreach FP` is false-positive unreachable nodes. `Loss` is the full-split selected-checkpoint loss.

| Run/seed | Role | Graphs | Exact | Raw | Corrected | Oracle | Derived F1 | Aux F1 | Convergence | P/D/M | Unreach FP | Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R001/42 | optimization | 192 | 192/192 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 192/192 | 0/0/0 | 0/399 | 0.000447 |
| R001/42 | internal_tune | 48 | 48/48 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 48/48 | 0/0/0 | 0/91 | 0.000624 |
| R002/43 | optimization | 192 | 192/192 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 192/192 | 0/0/0 | 0/399 | 0.000465 |
| R002/43 | internal_tune | 48 | 48/48 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 48/48 | 0/0/0 | 0/91 | 0.000653 |
| R003/44 | optimization | 192 | 192/192 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 192/192 | 0/0/0 | 0/399 | 0.000469 |
| R003/44 | internal_tune | 48 | 48/48 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 48/48 | 0/0/0 | 0/91 | 0.000652 |

All 240 training-view graphs were graph-exact in each run. Oracle and autonomous states had zero raw/corrected state errors, zero monotonicity interventions, and zero unreachable false positives. Because every graph was exact, the per-graph failure breakdown contains no premature, delayed, missed, or unreachable-false-positive graphs; this is not a held-out success claim.

## 4. Learning curves at all five registered points

`Train` is the logged optimization-step minibatch loss; `Tune` is the internal-tune loss. All five registered points were preserved; no point was dropped.

| Run | Step | Train loss | Tune loss | Tune graph exact | Tune raw balanced |
|---|---:|---:|---:|---:|---:|
| R001 | 500 | 0.001414 | 0.003946 | 1.000 | 1.000 |
| R001 | 1,000 | 0.001181 | 0.002117 | 1.000 | 1.000 |
| R001 | 1,500 | 0.000663 | 0.001356 | 1.000 | 1.000 |
| R001 | 2,000 | 0.000166 | 0.000919 | 1.000 | 1.000 |
| R001 | 2,500 | 0.000464 | 0.000624 | 1.000 | 1.000 |
| R002 | 500 | 0.001945 | 0.004059 | 1.000 | 1.000 |
| R002 | 1,000 | 0.001067 | 0.002145 | 1.000 | 1.000 |
| R002 | 1,500 | 0.000647 | 0.001379 | 1.000 | 1.000 |
| R002 | 2,000 | 0.000488 | 0.000943 | 1.000 | 1.000 |
| R002 | 2,500 | 0.000483 | 0.000653 | 1.000 | 1.000 |
| R003 | 500 | 0.001458 | 0.004096 | 1.000 | 1.000 |
| R003 | 1,000 | 0.000766 | 0.002199 | 1.000 | 1.000 |
| R003 | 1,500 | 0.001811 | 0.001418 | 1.000 | 1.000 |
| R003 | 2,000 | 0.000437 | 0.000963 | 1.000 | 1.000 |
| R003 | 2,500 | 0.000220 | 0.000652 | 1.000 | 1.000 |

The fixed final checkpoint was selected by protocol, not by the internal-tune ranking. The descriptive ranking selected step 2,500 for all three runs; the logged exact metric was tied at 1.000 across all five points, so the ranking's loss tie-break did not alter the pre-registered final-checkpoint policy.

## 5. Final checkpoints and post-training analysis

| Run | Seed | Parameter count | Step | Size (bytes) | SHA-256 |
|---|---:|---:|---:|---:|---|
| R001 | 42 | 42,498 | 2,500 | 529,525 | `12d57434f2cc5d7adb76337899129c67d29c310ed6ee127c6eaf6e18f9bf0fc6` |
| R002 | 43 | 42,498 | 2,500 | 529,525 | `72aed54f95ff92f65b72a254551681fc4c9f3599f5a53947858210d13f207fc5` |
| R003 | 44 | 42,498 | 2,500 | 529,525 | `e4e80da1308ea4988281d00b0413a38071b565f5eddb048f47e0b2df6b4d1128` |

Post-training analysis added **0 optimizer steps**. It loaded only the D1 training view, selected the 192 optimization and 48 internal-tune roles by role filtering, and never read held-out or OOD targets. Analysis runtimes were 1.881 s, 1.868 s, and 1.299 s (8 CPU threads), separate from training. Per-graph predictions, target first-reach arrays, raw/corrected/derived/auxiliary states, logits, and failure details are in each run's `analysis.json` and `per_graph_arrays.npz`; the raw prediction arrays use the protocol's node/time masks.

## 6. Resources and budget

| Item | Measured | Limit |
|---|---:|---:|
| New launches | 3 | 3 |
| New optimizer steps | 7,500 | 7,500 |
| Per-run wall | max 424.6 s | 1,800 s |
| Combined wall | 1,191.184 s | 5,400 s |
| Combined training elapsed | 1,172.975 s | 5,400 s |
| New checkpoint bytes | 1,588,575 (1.515 MiB) | 100 MiB |
| CPU math threads | 8 | 8 |
| GPU use | 0 | 0 |

All runs reported `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, `CUDA_VISIBLE_DEVICES=-1`, `torch intra=8`, `torch inter=8`, and `max_cuda_allocated_bytes=0`. Native task time limits were 31 minutes with an internal 1,800 s supervisor deadline; no run approached either limit.

## 7. Hashes

| Object | SHA-256 |
|---|---|
| Protocol v0.5.0 | `ae33e35f986406478cc1614ca7f30e5fcb96aa0914d42119c3030ec4042eb9dc` |
| R001 authorization | `c00116646bf3027bc4d128bdb7c7eb007d8a38da2502941f3b4692e83af2545b` |
| R002 authorization | `50a198f5341752b6464aab2d23f56f89835e571ecccadc58dac1c46b9dd537f2` |
| R003 authorization | `8f1b2301fb1830fcb3d4d33fbb9e4e026b7a1ec3387d52a0d8bf1769269e5ff4` |
| D1 parent content | `eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c` |
| D1 parent manifest | `e3d68e69f78bca97891883477e459d10d42d89988b89f7f0c22a2004b1ebaf84` |
| Training-view content | `654f84b37f625767a060b5c479ba486a535d11c2b6b52a24d973c788b209953c` |
| Training-view manifest | `3724c4826b33d1f2595fb812991f389d2bb984cd852729b14e8084f3215c83fa` |

Full per-run artifact hashes (`run_manifest.json`, `checkpoint_selection.json`, `events.jsonl`, `analysis.json`, `per_graph_arrays.npz`), launch metadata, quality logs, and every authorization are in `execution_manifest.json`. The three checkpoint hashes are distinct.

## 8. Dataset isolation and integrity

The only training source was `data/phase1a/v0.4.1-d1-train-view`: 240 graphs, split `train` only, with 192 optimization and 48 internal_tune graphs. The view content and manifest hashes match the approved authorization; the parent D1 content and manifest match the frozen D1 milestone. File hashes verified: inputs `687b24b560a0e844bd854baea434cfd52e77113dd1146a5436d20b5a336e4fe9`, targets `f4cb8090a64b197a7df5def433574816b34e8ae3e484707f5a1f268646698521`.

No held-out validation graph or target was read. No OOD data, D2/D3 data, or newly generated graph instance was used. The analysis code filters `split=train` by role and asserts exactly 192 + 48 graphs; per-graph records contain only those roles.

## 9. Quality and git

| Check | Result |
|---|---|
| `python -m pytest -q` | 115 passed, exit 0 |
| `python -m ruff check src tests experiments` | all checks passed, exit 0 |
| `python -m mypy src` | no issues in 25 source files, exit 0 |

Historical artifacts were not modified. Source HEAD before evidence commit: `74391667a752f08b8a54cc645f46f77d4db05009`; implementation commit: `331e87b81377d873f21a5e93b3b91f7f67115072`. The recovery evidence, final authorizations, launch records, and reports are committed locally. No push was performed.

## 10. Held-out recommendation

**GO for a separately authorized held-out evaluation; NO-GO for any implicit or current-session held-out access.**

The three recovery runs satisfy the mechanical completion, budget, checkpoint, CPU, dataset-isolation, and quality checks. That makes the recovery bundle eligible for a separate held-out-evaluation authorization and for G6/G7 evaluation under that authorization. It does **not** establish G6/G7 now: both original and recovery G6/G7 remain **UNEVALUATED**, and no held-out metric is reported here. The training-view metrics are saturated (240/240 graph-exact in every run) and must not be presented as evidence of generalization.

## 11. Honest limitations

- All neural metrics are in-sample training-view measurements.
- No formal neural IID or diagnostic evaluation was performed; counters remain zero.
- No OOD, D2/D3, GPU, predictor fitting, or hyperparameter search was performed.
- R001's wrapper exit field was null; completion is supported by native Task Scheduler result 0 and the verified manifest/checkpoint, with the null preserved in evidence.
- The internal-tune ranking is descriptive; the final step-2,500 checkpoint was fixed before training.

## 12. Evidence map

- `results/phase1a/recovery-r001/` — manifest, selection, events, checkpoint, analysis, per-graph arrays.
- `results/phase1a/recovery-r002/` — same, seed 43.
- `results/phase1a/recovery-r003/` — same, seed 44.
- `results/phase1a/recovery_preparation/three_seed_comparison.json` — §3 table.
- `results/phase1a/recovery_preparation/execution_manifest.json` — machine-readable execution, budget, counters, hashes, dataset, scheduler, and quality evidence.
- `results/phase1a/recovery_preparation/quality/` — pytest, Ruff, and Mypy logs.
- `results/phase1a/recovery_preparation/launch/` — wrappers, command records, logs, analysis/finalization scripts.
- `results/phase1a/recovery_preparation/scheduler_execution.json` — native task states and trigger checks.
