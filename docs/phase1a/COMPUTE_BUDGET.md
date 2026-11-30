# Phase 1A Compute Budget

Status: proposed planning limits, not measured usage.
Current authorized training runs: **0**.
Current authorized GPU experiments: **0**.

The purpose of Phase 1A is to understand one small model, not to optimize a
leaderboard. The budget is a hard boundary, not a target to consume.

## 1. Hard limits

| Resource | Proposed limit |
|---|---|
| Learned architectures | 1 |
| Trainable parameters | < 1,000,000; specified baseline 42,498 |
| Hidden dimension | 64 |
| Model seeds | 3: 42, 43, 44 |
| Tiny-overfit runs | 3 (one per seed) |
| Main training runs | 3 (one per seed) |
| Total training runs | 6 |
| Tiny-overfit steps | 5,000 per run |
| Main training steps | 20,000 per run |
| Total optimizer steps | at most 75,000 |
| Batch size | 32 graphs |
| GPU peak allocated memory | < 6 GiB |
| Wall clock per run | <= 30 minutes on the target GPU |
| Total training wall clock | <= 3 hours |
| Dataset size | 492 graphs maximum |
| Dataset generation wall clock | <= 10 minutes |
| Predictor fitting wall clock | <= 10 minutes, CPU only |
| Checkpoint storage | < 100 MB total |

The RTX 4060 Laptop has 8 GiB of VRAM. The 6 GiB ceiling leaves headroom
for the driver and allocator. A run that exceeds 6 GiB is stopped and
reported; it is not allowed to continue by reducing batch size after seeing
the result unless a new protocol version is approved.

## 2. Step accounting

```text
tiny:  3 seeds * 5,000 steps  = 15,000
main:  3 seeds * 20,000 steps = 60,000
total:                          75,000
```

An optimizer step is one parameter update after one batch. Evaluation
forward passes and checkpoint writes do not count as optimizer steps, but
their wall time counts against the run limit.

The early-stopping patience is 10 evaluations at 500-step intervals, so a
main run may stop before 20,000 steps. It may not extend beyond 20,000.

## 3. Run sequence and stop rules

1. Verify Phase 0 artifacts and the proposed protocol hash.
2. Run the exact MAX-REACH and MIN-PLUS controls; stop on any mismatch.
3. Build the dataset; stop on any audit failure.
4. Verify parameter count and a one-batch forward/backward pass.
5. Run tiny overfit for seeds 42, 43, 44; evaluate all 12 tiny graphs every
   500 steps and record the first all-exact step. Stop at that checkpoint or
   at 5,000 steps.
6. If G5 fails for any seed, stop before main training and report.
7. Run main training for seeds 42, 43, 44; select each checkpoint on the 48
   internal tune graphs, not on IID validation.
8. Freeze checkpoints, then evaluate untouched IID validation and the
   permutation checks.
9. If G6 or G7 fails, declare NO-GO for Phase 1B and do not tune.
10. Freeze all three checkpoints. The primary exploratory diagnostic uses
    pre-specified seed 42; all seeds are reported descriptively. Failure
    predictors are not fitted under the current authorization.

No stage may be skipped because an earlier stage looked promising. A failed
gate is a result, not an invitation to add runs.

## 4. Prohibited compute

- Optuna, random search, grid search, or manual hyperparameter sweeps.
- More than one architecture or more than three seeds.
- Extra seeds after seeing validation or diagnostic results.
- Mixed precision, autocast, TF32, quantization, or distributed training.
- Gradient accumulation used to simulate a larger batch beyond 32 graphs.
- Training on the diagnostic split.
- Generating or evaluating the OOD test split.
- Pretrained models, external inference APIs, or downloaded checkpoints.
- Large dataset generation beyond the 492-graph plan.

## 5. Reproducibility and resource logging

Every run records:

- source commit and clean-worktree flag;
- protocol version and SHA-256;
- Python, PyTorch, NumPy, CUDA, and GPU driver versions;
- CPU model, GPU model, and host RAM;
- all seeds and deterministic settings;
- exact parameter count from the constructed model;
- optimizer steps completed and wall clock;
- peak CUDA allocated and reserved bytes, if CUDA is used;
- checkpoint hash and internal tune metrics at each evaluation; validation
  metrics only after checkpoint freeze;
- command line and output directory.

A run without these fields is not a confirmatory artifact.

Reproducibility is reported at three separate levels: dataset regeneration
(byte-identical arrays and content hash), checkpoint inference (same checkpoint
and input, deterministic CPU hard states and logits within the stated
tolerance), and full training replication (requires a separately authorized
rerun and is not claimed). No extra training run is performed to assert the
third level.

## 6. Current authorization

| Activity | Status |
|---|---|
| Phase 1A planning | authorized |
| Model/control/test implementation | authorized, CPU-only conditional GO |
| Formal dataset generation | not authorized |
| Dataset target access for model evaluation | not authorized |
| Training / optimizer steps | not authorized |
| GPU experiments | not authorized |
| Failure-predictor fitting | not authorized |
| OOD generation or evaluation | not authorized |
| Package installation | not authorized |

The proposed six runs are a budget request for later human approval, not an
authorization. A protocol hash, a passing test suite, implementation commit, or
documentation check does not authorize dataset generation or execution. The
current implementation counters are: formal datasets generated 0, training
runs 0, optimizer steps 0, GPU experiments 0, OOD accesses 0.

## 7. Budget rationale

The model is small enough that 20,000 steps on at most 32-node graphs is
expected to be short on the target GPU, but this is an estimate, not a
measurement. The wall-clock and memory ceilings are deliberately below the
hardware limits. The run count is the minimum needed to see seed variation
for one architecture. Any additional run would answer a different question
and requires a new protocol.
