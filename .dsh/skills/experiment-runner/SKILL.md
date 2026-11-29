---
name: experiment-runner
description: >-
  Use before, during, and after an authorized experiment. Enforces a frozen
  protocol, preflight environment and seed checks, CPU-only Phase 0, immutable
  manifests, preserved logs and failures, and fail-closed resource limits.
metadata:
  author: NeuralExtrapolate
  version: "0.1.0"
  scope: project
user-invocable: true
---

# Experiment Runner

## When to use

Use for smoke tests, dataset generation, confirmatory evaluations, and any
command that produces research artifacts. Do not use it to authorize work. In
this checkpoint, Phase 0 execution is blocked; do not run a smoke test.

## Preflight

Before execution, record and verify:

- written human authorization and exact command;
- phase, protocol version, and gate configuration hash;
- clean or explicitly described Git working tree and commit;
- Python and package versions;
- CPU-only status for Phase 0;
- dataset configuration, split seeds, and generation seeds;
- output directory that does not overwrite a prior run;
- resource limits and the action taken if they are exceeded.

If a required item is missing, stop.

## Execution

1. Run the frozen command. Do not edit thresholds, seeds, metrics, or splits
   during the run.
2. Capture stdout, stderr, exit status, start/end time, and peak memory.
3. Write a machine-readable manifest before interpreting results.
4. Hash generated data files and the manifest.
5. On failure, preserve the raw log and mark the run failed. Do not delete it.
6. Never rerun selectively to obtain a preferred outcome. A correction needs a
   protocol amendment and a full rerun.

## Phase 0-specific rules

- No torch training loop, optimizer step, or model initialization for training.
- No GPU kernel is required; CPU execution is mandatory.
- Do not use held-out OOD/test data for design decisions.
- Generate the dataset and smoke metrics only after the gates are frozen.
- A failure of any mandatory gate produces NO-GO or BLOCKED, not an adjusted
  gate.

## Outputs

- results/<phase>/run manifest;
- environment record;
- raw logs;
- machine-readable metrics;
- explicit pass/fail per criterion;
- list of deviations and failures.

## Stop conditions

Stop if authorization, freeze hash, seeds, or environment are missing; if a
resource limit is hit; if a run modifies a frozen protocol; or if the result
would be used to tune on test data.
