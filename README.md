# NeuralExtrapolate

Understanding the computational and generalization limits of graph neural
algorithmic reasoning.

## Current status

Phase 0 execution is complete. The runner's mechanical gate decision is a
**GO for Phase 1 planning only**; human acceptance of the result is still
pending. The CPU-only pilot passed all seven frozen gates:

- 38 instances across 11 graph families, up to 64 nodes and 4,050 directed arcs;
- 76 synchronous BFS/Bellman-Ford executions, with 0 distance, reachability,
  convergence, or predecessor violations;
- 0 permutation mismatches over 1,267 nodes and 0 rebuild array mismatches;
- 1.875969 s wall time and 3,813,275 bytes Python traced peak;
- 0 PyTorch imports, 0 CUDA calls, 0 training runs, 0 OOD-test instances.

This is engineering validation. No neural model has been trained, and the
research hypothesis is untested. Do not cite Phase 0 as evidence about
extrapolation.

A Phase 1A implementation packet now exists under `docs/phase1a/`. Its status
is **proposed, pending execution approval**. A conditional scientific GO
authorized protocol correction and CPU-only implementation/verification of one
small BFS model, exact controls, a dataset builder, metrics, and training
infrastructure. No formal Phase 1A dataset has been generated, no checkpoint
has been trained, and no training, GPU experiment, predictor fitting, or OOD
evaluation is authorized.

Detailed Phase 0 result: docs/PHASE0_RESULTS.md.
Machine-readable gate report: results/phase0/pilot/metrics.json.
Phase 1A entry point: docs/phase1a/PHASE1A_RESEARCH_PLAN.md.

## Research question

Can extrapolation failures of recurrent graph neural algorithmic reasoners be
predicted by separating:

1. computational depth;
2. local transition error;
3. graph topology?

The plan, hypotheses, falsification rules, and proposed Phase 1 design are in
RESEARCH_PLAN.md. The Phase 1A packet narrows the first experiment to BFS
learnability and execution. The literature boundary is in
docs/LITERATURE_REVIEW.md. No novelty claim is made.

## Phase 0 result snapshot

| Item | Value |
|---|---|
| Protocol | neural-extrapolate-phase0 v1.0.0 |
| Protocol SHA-256 | 049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569 |
| Run source commit | 73c9bd42bd441b945229f4bb5739e322b679f989 |
| Dataset content SHA-256 | 1e091f42f98f11dcf2bd9351d7364c8e70df9cc31dc106207eaacec964c2febf |
| Gates passed | 7 / 7 |
| Decision | GO, infrastructure only |

The dataset separates graph inputs (inputs.npz) from exact algorithm targets
(targets.npz). Unreachable nodes use distance +infinity, reachable false,
selected predecessor -1, and an empty valid-predecessor set. Predecessor
certificates are set-valued; an arbitrary selected predecessor is not
permutation-equivariant.

## Phase 1A proposal at a glance

| Item | Proposed value |
|---|---|
| Task | synchronous unweighted BFS |
| Model | BFS-MPNN-GRU-64 |
| Trainable parameters | 42,498 analytical; runtime check required |
| Dataset | 12 tiny + 240 train (192 optimization + 48 tune) + 120 IID validation + 120 diagnostic = 492 |
| Exact controls | MAX-REACH and MIN-PLUS, 0 mismatches |
| Seeds | 42, 43, 44 |
| Runs | 6 proposed; 0 authorized, 0 executed |
| Gates | G1-G10 proposed; none passed |
| Implementation | controls, builder, untrained model, losses, metrics, training infrastructure, checkpoint evaluation CLI, tests |
| OOD | reserved seed 20261133 ungenerated and closed |

The proposed protocol is `configs/phase1a/proposed_protocol_v0.3.0.json`
(PA-002 capacity amendment; SHA-256
`dd139c6d05d485db8c981d855f7dff52947310087d7214df055943122317d714`). The
v0.2.0 file, its hash, and its NO-GO evidence are preserved. See
`docs/phase1a/PA002_CAPACITY_AMENDMENT.md`. The hash is not authorization.

## Reproduce Phase 0

From the repository root, in an environment with NumPy 2.5.2, NetworkX 3.6.1,
pytest 9.1.1, and Python 3.13:

    python -m pytest -q
    python -m ruff check src tests experiments
    python -m mypy src
    python experiments/run_phase0_smoke.py --output results/phase0/pilot-rebuild

The smoke command refuses a non-empty output directory and refuses any protocol
whose SHA-256 differs from the frozen value. The official artifact is
results/phase0/pilot; do not overwrite it.

## Repository layout

    configs/        frozen Phase 0 protocol and proposed Phase 1A protocol
    docs/           protocols, results, environment, governance, limitations
    docs/phase1a/   proposed Phase 1A implementation and protocol packet
    experiments/    deterministic Phase 0 dataset build and frozen smoke gates
    results/        immutable Phase 0 artifacts
    src/            algorithms, data, models, losses, metrics, training infrastructure
    tests/          deterministic unit and integration tests
    .dsh/skills/    eight project-specific instruction skills

Full tree: docs/REPOSITORY_TREE.md.

## Scope and constraints

- Phase 0 is CPU-only and complete.
- Phase 1A implementation and CPU-only synthetic verification are authorized
  under the conditional GO.
- Formal Phase 1A dataset generation, training/optimizer steps, GPU runs,
  predictor fitting, and OOD evaluation are not authorized.
- Future models must stay below 1,000,000 trainable parameters and fit the
  8 GB RTX 4060 Laptop VRAM budget; both must be measured, not assumed.
- Sparse graphs; NumPy, NetworkX, PyTorch, pytest.
- No pretrained language models, external inference APIs, or unreviewed
  third-party training scripts.
- No remote push without explicit authorization.
- The reserved OOD-test seed has not been generated or opened.

## Read order

1. AGENTS.md - canonical repository rules.
2. docs/PHASE0_RESULTS.md - measured Phase 0 evidence.
3. docs/phase1a/PHASE1A_RESEARCH_PLAN.md - proposed Phase 1A plan and audit.
4. docs/phase1a/PREREGISTRATION.md - proposed gates and authorization block.
5. RESEARCH_PLAN.md - project hypotheses and later phases.
6. docs/LIMITATIONS.md - what the evidence cannot support.
7. docs/PHASE0_PROTOCOL.md - frozen Phase 0 protocol.
8. docs/LITERATURE_REVIEW.md - limited, dated overlap review.

## Next action

Human review of PA-002 and the v0.3.0 protocol hash. Code, CPU capacity
preflight, and CPU-only tests are implemented; formal generation remains
NO-GO. The next scientific step is a separate explicit execution
authorization naming the approved hash, dataset build, and run budget.
Training is not authorized by this checkpoint, and the OOD-test split remains
closed.
