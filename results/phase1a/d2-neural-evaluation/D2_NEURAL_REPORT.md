# D2 neural extrapolation diagnostic

All three frozen recovery checkpoints completed evaluation. Each reproduced all 120 accepted D2 trajectories in both rollout modes, with zero raw visited errors and zero monotonicity interventions. The measured D1 IID endpoints were also 1.0 raw oracle balanced accuracy and 120/120 autonomous graph-exact per seed. This exploratory D2 diagnostic is a compound near-OOD development shift covering BFS depths 9–16. Its accuracy has no acceptance threshold. The historical 480/360 IID execution-compliance failure and original v0.4.1 unevaluated G6/G7 dispositions still apply.

## Evaluator and authorization

The corrected evaluator verifies the diagnostic split, protocol hashes, dataset bytes, checkpoint bytes and metadata, stage, modes, seeds, step 2,500, and CPU FP32 with eight math threads. It retains oracle-conditioned visited/frontier input with latent carryover and autonomous recurrent rollout with a node-count horizon. BFS depth is used for reporting only. Runtime parameter count was 42,498 per model. The model ran in evaluation mode under inference mode.

A primary checkpoint–graph pair is charged once when its oracle batch starts. Oracle and autonomous graph rollouts are charged separately with 360 in each mode. For each seed the selected 20 and remaining 100 graphs were evaluated as separate batches in both modes, then the 20 selected graphs ran with the preselected oracle permutations. Each selected primary oracle prediction served as the permutation reference. All reservations were recorded before the model calls and all predictions were persisted before reporting. Failed or interrupted starts would remain charged.

| Count | Authorized | Started | Persisted |
| --- | ---: | ---: | ---: |
| model forward calls | 15 | 15 | 15 |
| permutation oracle rollouts | 60 | 60 | 60 |
| permutation pairs | 60 | 60 | 60 |
| permutation reference rollouts | 0 | 0 | 0 |
| primary autonomous rollouts | 360 | 360 | 360 |
| primary oracle rollouts | 360 | 360 | 360 |
| primary pairs | 360 | 360 | 360 |

One process ran 15 batched model calls and 471 recurrent batch rounds. No execution failed or was interrupted. The 60 additional permutation graph rollouts are outside the 720 primary graph rollouts. Synthetic verification passed 132 tests, including 17 diagnostic cases. Scoped Ruff and Mypy passed. Repository-wide Ruff returned the seven preserved findings listed in [quality.json](quality.json). Reconstruction from only 18 persisted files reproduced 17 reports and consolidated arrays byte for byte without running a model.

## Metrics by seed

| Seed | Status | Oracle raw / corrected balanced accuracy | Autonomous raw / corrected balanced accuracy | Autonomous raw / corrected graph-exact | Loss in each mode |
| ---: | --- | --- | --- | --- | ---: |
| 42 | COMPLETE | 1.000000 / 1.000000 | 1.000000 / 1.000000 | 120/120 / 120/120 | 0.000225676180 |
| 43 | COMPLETE | 1.000000 / 1.000000 | 1.000000 / 1.000000 | 120/120 / 120/120 | 0.000226636184 |
| 44 | COMPLETE | 1.000000 / 1.000000 | 1.000000 / 1.000000 | 120/120 / 120/120 | 0.000232600607 |

For every seed, both modes agreed on all hard-state results. The following counts apply to each mode separately.

| Metric | Numerator / denominator |
| --- | --- |
| Raw and corrected visited TPR | 31,223 / 31,223 |
| Raw and corrected visited TNR | 10,947 / 10,947 |
| Raw and corrected visited state errors | 0 / 42,170 |
| Derived and auxiliary frontier precision and recall | 1,924 / 1,924 each |
| Derived and auxiliary frontier F1 | 3,848 / 3,848 each |
| Empty-frontier accuracy | 874 / 874 |
| Terminal-empty and convergence agreement | 120 / 120 each |
| Reach timing, exact | 2,044 / 2,044 nodes |
| Reach timing, premature, delayed or missed | 0 / 2,044 each |
| Unreachable node ever or finally falsely reached, raw or corrected | 0 / 104 each |
| Monotonicity interventions | 0 / 42,170 |

Predicted convergence matched symbolic convergence on every graph and ranged from round 10 to 17. First-error histograms were empty for raw and corrected states in both modes. Their quantiles are undefined. All graphs have cross-seed failure pattern `000`. Pairwise failure-set Jaccard is undefined because every union is empty.

## Subgroup autonomous graph-exact accuracy

| Group | Subgroup | Graphs per seed | Seed 42 | Seed 43 | Seed 44 |
| --- | --- | ---: | ---: | ---: | ---: |
| BFS depth | 9 | 35 | 35/35 | 35/35 | 35/35 |
| BFS depth | 10 | 35 | 35/35 | 35/35 | 35/35 |
| BFS depth | 11 | 22 | 22/22 | 22/22 | 22/22 |
| BFS depth | 12 | 12 | 12/12 | 12/12 | 12/12 |
| BFS depth | 13 | 8 | 8/8 | 8/8 | 8/8 |
| BFS depth | 14 | 3 | 3/3 | 3/3 | 3/3 |
| BFS depth | 15 | 3 | 3/3 | 3/3 | 3/3 |
| BFS depth | 16 | 2 | 2/2 | 2/2 | 2/2 |
| Graph family | cycle | 6 | 6/6 | 6/6 | 6/6 |
| Graph family | directed_dag | 22 | 22/22 | 22/22 | 22/22 |
| Graph family | disconnected | 22 | 22/22 | 22/22 | 22/22 |
| Graph family | grid | 8 | 8/8 | 8/8 | 8/8 |
| Graph family | isolated | 8 | 8/8 | 8/8 | 8/8 |
| Graph family | path | 8 | 8/8 | 8/8 | 8/8 |
| Graph family | tie | 22 | 22/22 | 22/22 | 22/22 |
| Graph family | tree | 24 | 24/24 | 24/24 | 24/24 |
| Graph size | 16-23 | 44 | 44/44 | 44/44 | 44/44 |
| Graph size | 24-31 | 19 | 19/19 | 19/19 | 19/19 |
| Graph size | 32 | 1 | 1/1 | 1/1 | 1/1 |
| Graph size | 8-15 | 56 | 56/56 | 56/56 | 56/56 |
| Density | 0.10-&lt;0.20 | 67 | 67/67 | 67/67 | 67/67 |
| Density | 0.20-&lt;0.30 | 3 | 3/3 | 3/3 | 3/3 |
| Density | &lt;0.10 | 50 | 50/50 | 50/50 | 50/50 |
| Directedness | directed | 22 | 22/22 | 22/22 | 22/22 |
| Directedness | undirected | 98 | 98/98 | 98/98 | 98/98 |
| Reachability | 0.50-&lt;0.75 | 10 | 10/10 | 10/10 | 10/10 |
| Reachability | 0.75-&lt;1.00 | 24 | 24/24 | 24/24 | 24/24 |
| Reachability | all | 86 | 86/86 | 86/86 | 86/86 |
| First error round | none | 120 | 120/120 | 120/120 | 120/120 |

## Registered D2 permutation checks

| Seed | Selected graphs | Mismatching hard states | Maximum absolute FP32 visited-logit error | Affected graphs / rounds | G4 D2 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 42 | 20 | 0 | 0.0 | 0 / 0 | PASS |
| 43 | 20 | 0 | 0.0 | 0 / 0 | PASS |
| 44 | 20 | 0 | 0.0 | 0 / 0 | PASS |

The frozen tolerance was `1e-5`. Each permutation has its graph ID, seed, and discrepancy fields in the per-seed evidence. The three passes establish the D2 part of G4.

## Failure-prediction feasibility

| Definition | Availability | Undefined observations per seed |
| --- | --- | ---: |
| P0 | Observable size, edge count, density | 0 |
| P1 | Oracle-dependent BFS depth and log1p depth | 0 |
| P2 | Registered observable topology | 0 |
| P3 | Oracle-dependent local transition-error summaries with latent carryover | 0 |
| P4 | Oracle-assisted combination of P1, P2 and P3 | 0 |

The failure target has 0 positives and 120 negatives per seed. All five feature sets have 120 complete rows per seed. The registered five-fold graph-grouped, family-stratified design is infeasible for this degenerate target. No folds were assigned and no predictors were fitted.

## Resources and integrity

The process took 4.344 s wall time. Its sampled Windows peak working set was 557,391,872 bytes (531.57 MiB). Cumulative process CPU time was not recorded. The same interpreter and host were inventoried after the run. [Environment record](environment.json)

Evidence checks matched 205 indexed historical identities before and after, including canonical datasets, G5 and checkpoint bytes. The historical D2 manifest Git blob uses LF, while the verified canonical file in this worktree uses CRLF. A checkout that produces LF will fail the raw-byte identity check.

| Identity | SHA-256 or Git commit |
| --- | --- |
| Evaluator source commit | `9886ce7072a46872e135cef60f428dbf28c516a9` |
| Diagnostic authorization | `abe784b5fd3d8d95c62c3731fa434675f919f230920aeaae1df233b5973b340b` |
| Checkpoint protocol | `ae33e35f986406478cc1614ca7f30e5fcb96aa0914d42119c3030ec4042eb9dc` |
| Dataset-generation protocol | `4f0c7e040c04797633cb6b1f0cea92e0083152bcae4330d1cf4e59a9b7d17b09` |
| D2 content | `b75f4f07f163cd3e8304fb294702c6ef2529eb0519cf7d026431b91eb58a5e1f` |
| D2 canonical manifest | `dd81e35d5d86f5c8e7b2da110efb459fb82481d9b781ec117ea4c75e65c6c107` |
| D2 canonical inputs | `e3c54055f292b003dcb5bc624849823064ed3fb37f7292fcb9531cb76672dbb6` |
| D2 canonical targets | `01a6190992e294ea32e46328970fdbf7ec2d6f5ca8956be1ad7e12cd02aba903` |
| Accepted D2 evidence manifest | `3823ec667b58f58971203ae3de6e0fb6f3c35ad93bdd746386d3e586e84a388f` |
| Ordered D2 graph IDs | `90a21239f39c7b93a26797b220d4a58a3440c114075c4e8504c834ecded0df0a` |
| Seed 42 checkpoint | `12d57434f2cc5d7adb76337899129c67d29c310ed6ee127c6eaf6e18f9bf0fc6` |
| Seed 43 checkpoint | `72aed54f95ff92f65b72a254551681fc4c9f3599f5a53947858210d13f207fc5` |
| Seed 44 checkpoint | `e4e80da1308ea4988281d00b0413a38071b565f5eddb048f47e0b2df6b4d1128` |
| Execution ledger | `8744eab12504e2ac91f17ca8b2add7847a6f80682f48f1c3b06dd32f4af9f13d` |
| Seed 42 consolidated predictions | `cc0f56d37e70e80daa75e175cea85929008c29d612c7f77b02b4032659a0e2f5` |
| Seed 43 consolidated predictions | `ca0c94ddde1b95ffecb585793c2bac64b032b586e8b988f78b19aaec4215fda2` |
| Seed 44 consolidated predictions | `13ab4c8b5f2bb9b9d7a3a2b0bf27622fdd6a6ae2350658b0d11e2603b94a5c29` |

Raw FP32 logits, derived states and symbolic trajectories are preserved in the per-forward arrays and consolidated seed archives. The full per-graph metrics, subgroup counts, first-error timing and per-graph predictions are indexed by the [evidence manifest](evidence_manifest.json).

## G0–G10

- **G0** Current D2 diagnostic stayed inside its separate cap. Historical IID compliance remains FAIL at 480 physical passes for a cap of 360.
- **G1** Phase 0 anchors and accepted dataset identities verified in the current worktree.
- **G2** Preserved MAX-REACH and MIN-PLUS controls for accepted D0, D1 and D2 report zero mismatches.
- **G3** Diagnostic checked 42,498 runtime trainable parameters for each frozen checkpoint.
- **G4** D2 PASS for all three seeds. The complete registered other-split G4 slate was not established by this campaign.
- **G5** Accepted tiny-overfit evidence retained.
- **G6** Recovery measured balanced visited accuracy 1.0 for each seed. Historical execution compliance remains FAIL. Original v0.4.1 UNEVALUATED.
- **G7** Recovery measured 120/120 autonomous graph-exact for each seed. Historical execution compliance remains FAIL. Original v0.4.1 UNEVALUATED.
- **G8** D2 CPU resource measurements archived. No campaign-wide G8 verdict declared.
- **G9** Prior dataset regeneration and training provenance retained. D2 report reconstruction is byte-identical. No same-input D2 neural forward was repeated and this campaign does not establish that part of G9.
- **G10** Zero reserved confirmatory OOD access, generation, or evaluation in D2.

The accepted count is 492 globally distinct graphs, with zero accepted D3 datasets. Cumulative training launches remain 8. This work added zero training launches, optimizer steps, IID passes, predictor fits, GPU experiments and reserved OOD accesses.

## Next experiment

Under separate authorization, preregister a development stress test that varies source depth within matched graph family and size strata while holding the three checkpoints and thresholds fixed. Report exact first reach and oracle transition metrics. The two depth-16 D2 examples provide limited coverage, and the current compound shift leaves depth-specific effects unresolved.
