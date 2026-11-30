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

This is engineering validation. No neural model exists, and the research
hypothesis is untested. Do not cite Phase 0 as evidence about extrapolation.

Detailed result: docs/PHASE0_RESULTS.md.
Machine-readable gate report: results/phase0/pilot/metrics.json.

## Research question

Can extrapolation failures of recurrent graph neural algorithmic reasoners be
predicted by separating:

1. computational depth;
2. local transition error;
3. graph topology?

The plan, hypotheses, falsification rules, and proposed Phase 1 design are in
RESEARCH_PLAN.md. The literature boundary is in docs/LITERATURE_REVIEW.md. No
novelty claim is made.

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

## Reproduce

From the repository root, in an environment with NumPy 2.5.2, NetworkX 3.6.1,
pytest 9.1.1, and Python 3.13:

    python -m pytest -q
    python -m ruff check src tests experiments
    python -m mypy --explicit-package-bases src
    python experiments/run_phase0_smoke.py --output results/phase0/pilot-rebuild

The smoke command refuses a non-empty output directory and refuses any protocol
whose SHA-256 differs from the frozen value. The official artifact is
results/phase0/pilot; do not overwrite it.

## Repository layout

    configs/        frozen Phase 0 protocol
    docs/           protocol, results, environment, governance, limitations
    experiments/    deterministic dataset build and frozen smoke gates
    results/        immutable Phase 0 artifacts
    src/            algorithms, data, evaluation, and empty future modules
    tests/          deterministic unit and integration tests
    .dsh/skills/    eight project-specific instruction skills

Full tree: docs/REPOSITORY_TREE.md.

## Scope and constraints

- Phase 0 is CPU-only.
- No neural training is authorized.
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
3. RESEARCH_PLAN.md - hypotheses and the next experiment.
4. docs/LIMITATIONS.md - what the evidence cannot support.
5. docs/PHASE0_PROTOCOL.md - frozen protocol.
6. docs/LITERATURE_REVIEW.md - limited, dated overlap review.
7. docs/ENVIRONMENT_READINESS.md - current environment status.

## Next action

Human review of Phase 0, then a separately frozen Phase 1A feasibility protocol
covering the reserved train/validation seeds, parameter-counted recurrent
baseline, grouped analysis, and resource measurements. Phase 1A training
requires explicit authorization. The OOD-test split remains closed.
