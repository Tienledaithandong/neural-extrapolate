---
name: compute-budget
description: >-
  Use before any dataset generation, benchmark, profile, or training run.
  Enforces CPU-only Phase 0, measured memory and time accounting, sparse
  representations, fewer than one million future trainable parameters, and a
  hard 8 GB VRAM / 16 GB RAM environment.
metadata:
  author: NeuralExtrapolate
  version: "0.1.0"
  scope: project
user-invocable: true
---

# Compute Budget

## Fixed environment

- CPU: AMD Ryzen 7 7840H, 8 cores / 16 threads.
- RAM: 16,309,932,288 bytes (~15.19 GiB).
- GPU: RTX 4060 Laptop, 8,188 MiB, driver 581.86.
- Phase 0: CPU only.
- Future model cap: strictly fewer than 1,000,000 trainable parameters.

## Procedure

1. State the planned command, data size, algorithm, and expected peak memory.
2. Confirm Phase 0 is CPU-only and contains no training.
3. Prefer sparse graph storage; estimate arcs and state records rather than
   materialising dense matrices.
4. Record wall time, CPU time, peak resident memory, and exit status.
5. For future neural work, record parameter count and peak VRAM from a measured
   profile, not from an estimate.
6. If a limit is approached, stop and report. Do not silently reduce the
   dataset, sequence length, batch size, or evaluation scope.
7. Any budget change requires human authorization and a protocol amendment.

## Hard stop conditions

- Phase 0 command requests CUDA or a training loop.
- A model has 1,000,000 or more trainable parameters.
- Peak VRAM exceeds 8,188 MiB or leaves no safety margin.
- Peak RAM risks exhausting the machine.
- The run opens held-out OOD/test data without authorization.
- The run overwrites a prior artifact instead of creating a new version.

## Outputs

A resource record with measured values, thresholds, margin, and an explicit
within-budget or stop decision.
