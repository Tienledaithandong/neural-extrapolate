# Phase 1A Formal Dataset Generation Report

**Decision: NO-GO for dataset acceptance.**

**Approved source commit:** `add8669bcb719238ea5c61c83b61ee4f146fc23d`

**Protocol:** `configs/phase1a/proposed_protocol.json`, version `0.2.0`, SHA-256 `c75b5b68a4a7e990ab56c71f6f1db803ab034ff08fb133dba4c12823b3a2c1c2`.

The dataset-generation authorization was recorded at `authorization/phase1a_dataset_generation.json` and validated by the implemented `validate_authorization` mechanism. The preflight stopped before any builder invocation because the approved protocol is internally infeasible under its own audit policy.

## Preflight evidence

- Worktree was clean at preflight; source commit and protocol hash matched the approval.
- All six frozen Phase 0 artifact hashes matched. Phase 0 dataset content hash was `1e091f42f98f11dcf2bd9351d7364c8e70df9cc31dc106207eaacec964c2febf` (38 instances).
- `data/phase1a/v0` did not exist. No conflicting formal dataset artifacts were present.
- `pytest`: 63 passed in 5.13 s. Ruff: all checks passed. Mypy: no issues in 34 source files.
- Authorization validation succeeded before the feasibility stop.

## Blocking contradiction

The protocol requires 492 unique graphs with **global** exact-duplicate detection and **zero cross-split isomorphism**. The `path` and `cycle` generators are determined solely by node count `n` up to isomorphism. Tiny permits `n = 4..8`; the other splits permit `n = 8..32`. Thus each family has at most 29 distinct structures across the whole dataset.

Configured allocations require:

| Split | Path | Cycle |
|---|---:|---:|
| Tiny | 1 | 1 |
| Train | 18 | 18 |
| IID validation | 9 | 9 |
| Development diagnostic | 15 | 15 |
| **Total** | **43** | **43** |

Each family requires 43 graphs but only 29 distinct structures exist: a shortfall of 14 per family. Duplicate rejection would exhaust before the required counts. Relaxing duplicate/isomorphism rules, changing node bounds, substituting families, or reducing counts would be a protocol change; none was made.

## Generation and verification status

- Builder invocations: **0**; no failed generation attempt occurred because the contradiction is established before running.
- Formal graphs generated or accepted: **0**.
- Rejection counts/reasons: **not measured** (no build attempted).
- Symbolic per-graph controls, cross-check against NetworkX, frontier/first-reach/terminal checks: **not run** on formal data because no formal data exists.
- Duplicate/isomorphism audit: **not run**; the governing policy is global exact structure and zero cross-split isomorphism.
- Distribution analysis, reproducibility regeneration, and resource measurements: **not run**.
- Neural training, optimizer steps, GPU work, neural IID/development evaluation, predictor fitting, and OOD access: **none**.

## Gate status

| Gate | Status |
|---|---|
| G0 authorization | Dataset-generation authorization recorded; no training authorization |
| G1 Phase 0 integrity | Passed; all six hashes and content hash unchanged |
| G2 exact controls | Not executed on formal data |
| G3 parameter count | Not relevant to this build; no model run |
| G4 permutation checks | Not executed on formal data |
| Dataset acceptance | **NO-GO** |

## Required resolution

A separately reviewed and approved protocol revision must resolve the path/cycle uniqueness contradiction, with a new protocol version/hash and new authorization. No such revision was made here.

## Proposed first tiny-overfit command (not authorized, not executed)

```text
python experiments/phase1a/run_training.py --config configs/phase1a/proposed_protocol.json --stage tiny-overfit --seed 42 --device cuda --output results/phase1a/tiny-seed42 --authorization <training-authorization.json>
```

This command is recorded only as the proposed next experiment. It requires separate explicit training/GPU authorization; it was not run.

## Counters

- Accepted formal Phase 1A datasets: **0**
- Training runs: **0**
- Optimizer steps: **0**
- GPU experiments: **0**
- Neural IID evaluations: **0**
- Neural development diagnostic evaluations: **0**
- OOD accesses: **0**
