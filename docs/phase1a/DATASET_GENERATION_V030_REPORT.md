# Phase 1A v0.3.0 Formal Dataset Generation Report

**Decision: NO-GO for dataset acceptance.** The single authorized build exhausted
the registered rejection budget before writing any dataset artifact. No partial
data was accepted, and no alternative seed or protocol change was attempted.

**Approved source commit:** `5ed9c1519210c02c0fd3aca04f951dada0e082e2`

**Protocol:** `configs/phase1a/proposed_protocol_v0.3.0.json`, version `0.3.0`,
SHA-256 `dd139c6d05d485db8c981d855f7dff52947310087d7214df055943122317d714`.

**Authorization:** `authorization/phase1a_dataset_generation_v0.3.0.json`,
SHA-256 `772217fc52b83658fb638ab5feceb9d167712a72b299d50253be83c37173b234`.
One dataset build was authorized for attempt `phase1a-v0.3.0-build-001` with
CPU-only, 30-minute, 8-GiB, no-network, no-OOD limits.

**Machine-readable evidence:** `results/phase1a/v0.3.0_build_evidence.json`,
SHA-256 `21e8e9b25339e59dbd4c669295f71c27e524b721cb60304f87d9354622e80882`.
Raw process record: `results/phase1a/v0.3.0_build_attempt.json`, SHA-256
`0ffda57b7ac089600307db527777a40c808ac11da75614dc2bb1dadfde9a8ebe`.

## Preflight

All mandatory preconditions passed before authorization and before execution:

- worktree clean at the approved source commit `5ed9c15`;
- exact protocol hash `dd139c6...`;
- all six frozen Phase 0 artifact hashes and the Phase 0 dataset content hash
  `1e091f42...` unchanged;
- historical v0.2.0 protocol, NO-GO report, preflight, and authorization
  preserved; v0.2.0 authorization correctly rejected for v0.3.0;
- capacity preflight `necessary_checks_passed`, 270/270 deterministic slots;
- canonical output directory absent, with no conflicting artifacts;
- reserved OOD master seed and `ood` domain blocked by `derive_seed`;
- pytest 75 passed, Ruff all checks passed, Mypy no issues in 23 files.

The deterministic capacity matching is **feasibility evidence only**. The
`_maximum_matching` witness is discarded by `capacity_preflight` and is not
consumed by `_generate_split`; generation uses only registered seeds and
constraints. Consequently 270/270 matching did not prevent bounded-rejection
failure at a specific target depth.

## Authorized build and failure

The single authorized builder invocation exited with code **1** after
**11.70 s** wall time and **54.93 MiB** peak RSS. It stopped before
`generate_dataset` wrote `inputs.npz`, `targets.npz`, or `manifest.json`.
The canonical output directory does not exist.

Failure detail:

| Field | Value |
|---|---|
| Split | `development_diagnostic` |
| Family | `grid` |
| Global split ordinal | 43 (zero-based; sixth grid instance) |
| Target depth | 12 |
| Candidate attempts | 100 / 100 |
| Rejections | 43 exact-structure duplicate, 31 source-depth unavailable, 26 generator rejected |
| Instances generated in memory before failure | 415 |
| Formal instances persisted or accepted | 0 |

The 415 in-memory instances were not retained, serialized, or accepted. They
comprised tiny 12, train 240, validation 120, and 43 diagnostic instances
(path 8, cycle 6, tree 24, grid 5) before the failed target. The builder does
not record per-candidate `n` values at exhaustion, so those are unavailable.

## Verification status

- Symbolic per-graph verification: **not run**; there is no formal dataset.
- NetworkX comparison, BFS/MAX-REACH/MIN-PLUS checks, timing, terminal and
  unreachable checks: **not run on formal data**.
- Duplicate/isomorphism audit of formal data: **not run**; no artifact.
- Distribution audit: **not run**; no artifact.
- Deterministic regeneration: **not run**; the canonical build failed.
- Neural training, optimizer steps, GPU work, neural IID/diagnostic
  evaluation, predictor fitting, and OOD access: **none**.

## Gates

| Gate | Status |
|---|---|
| G0 authorization | Dataset-generation authorization recorded; training not authorized |
| G1 Phase 0 integrity | Passed; six artifacts and dataset content hash unchanged |
| G2 exact controls | Not executed; no formal dataset |
| G3 parameter count | Not relevant; no model run |
| G4 permutation checks | Not executed; no formal dataset |
| Dataset acceptance | **NO-GO** |

## Counters

- Accepted formal datasets: **0**
- Accepted formal instances: **0**
- Training runs: **0**
- Optimizer steps: **0**
- GPU experiments: **0**
- Neural IID evaluations: **0**
- Neural diagnostic evaluations: **0**
- OOD accesses: **0**

## Required next action

Human review of the failure is required. No automatic protocol amendment,
seed change, quota change, attempt-limit increase, depth relaxation, or
uniqueness-policy change is authorized. A successful canonical dataset is a
precondition for the proposed seed-42 tiny-overfit run:

```text
python experiments/phase1a/run_training.py --config configs/phase1a/proposed_protocol_v0.3.0.json --stage tiny-overfit --seed 42 --device cuda --output results/phase1a/tiny-seed42 --authorization <authorization.json>
```

That command was **not executed** and remains unauthorized.
