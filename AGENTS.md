# AGENTS.md - NeuralExtrapolate repository rules

This file is the canonical repository-level instruction source. Operational
details live in docs/AGENT_WORKFLOW.md, docs/RESEARCH_GOVERNANCE.md,
docs/SKILL_REGISTRY.md, and .dsh/skills/. Do not duplicate conflicting rules
in CLAUDE.md. Claude Code is not the active harness for this project.

## Current status: Phase 0 mechanical GO; human acceptance pending

The CPU-only Phase 0 pilot passed all seven frozen gates on 38 instances. The
runner's decision is a GO recommendation for Phase 1 planning, not a
self-approved phase transition.
Protocol: configs/phase0_protocol.json (SHA-256
049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569). Formal run
source commit: 73c9bd42bd441b945229f4bb5739e322b679f989. See
docs/PHASE0_RESULTS.md and results/phase0/pilot/metrics.json.

This is engineering validation only. No neural model exists, no training has
run, and the depth/local-error/topology hypothesis is untested. Phase 1A
planning is authorized; Phase 1A execution and every training run require a
new frozen protocol and explicit human authorization. The reserved OOD-test
split remains ungenerated and closed.

A Phase 1A scientific planning packet is present under `docs/phase1a/` with
proposed protocol `configs/phase1a/proposed_protocol.json`. Its status is
`proposed-pending-human-approval`. The packet contains no implementation,
dataset, checkpoint, run, or result. No Phase 1A dataset generation, model
implementation, training, GPU experiment, or OOD evaluation is authorized.
A protocol hash or a planning commit is not authorization.

## Instruction precedence

1. Human researcher authorization.
2. Frozen research protocols and scientific integrity.
3. This repository's AGENTS.md and protocol documents.
4. Science Superpowers methodology, when actually installed and active.
5. Software engineering workflows (Superpowers, Ponytail, pytest).
6. Token efficiency and code minimization.

Scientific validity outranks convenience, token savings, and favorable results.
When instructions conflict, stop and ask the human researcher.

## Non-negotiable scientific rules

- Never fabricate results, citations, proofs, experiment logs, or novelty claims.
- Never modify a frozen evaluation protocol after observing confirmatory results.
  A correction requires a documented protocol version change, a rationale, and
  a full rerun; preserve the old version and results.
- Label work as exploratory or confirmatory. Keep them in separate artifacts.
- Preserve negative results, failed runs, and superseded manifests.
- Never silently change random seeds, datasets, metrics, split boundaries, or
  hyperparameters. Record every actual seed and version.
- Never tune on held-out OOD/test data. Test sets are opened only for a frozen
  confirmatory evaluation.
- Never delete validation code, tests, or audit checks to make a result pass.
- Never bypass CPU, memory, VRAM, or parameter-count limits.
- Never proceed through an explicit scientific gate without human authorization.
- Report measured evidence separately from hypotheses, assumptions, and
  unverified literature claims.
- If a literature source cannot be accessed or verified, mark it unverified and
  do not reconstruct its contents from memory.

## Phase and compute boundaries

- Phase 0 is CPU-only.
- No neural-network training is authorized in Phase 0.
- Phase 1A planning is authorized. No Phase 1A dataset generation, model
  implementation, training, GPU experiment, or OOD evaluation begins until
  explicit human authorization names the approved protocol and budget.
- Future neural models must have fewer than 1,000,000 trainable parameters and
  must fit within 8 GB VRAM on the RTX 4060 Laptop GPU. Profile before running.
- Do not use pretrained language models, external inference APIs, or unreviewed
  third-party scripts.
- Do not install packages, grant permissions, or modify the environment without
  human review. The current environment was inspected, not installed or altered.

## Software rules

- Python 3.11+, NumPy, NetworkX, PyTorch, and pytest are the approved stack.
- Prefer sparse graph representations; do not materialise dense adjacency
  matrices except in small, explicit tests.
- Use simple functional implementations. Do not add abstractions, models, or
  architectures before evidence requires them.
- Cross-validate symbolic algorithm implementations against independent
  NetworkX references.
- Every correctness claim needs a deterministic test. Add property-based tests
  where the dependency is available and reviewed.
- Treat algorithm outputs, splits, manifests, and metrics as auditable artifacts.
- Commit meaningful reproducibility checkpoints. Do not push to a remote without
  explicit authorization.

## Literature rules

- Cite only sources actually accessed. Record URL, access date, and verification
  status in docs/LITERATURE_REVIEW.md.
- Separate established findings, proposed hypotheses, unverified assumptions,
  and research gaps.
- Do not claim novelty without a documented literature search and human review.

## Required pre-execution check

Before any Phase 0 run, the operator must:

1. Read docs/RESEARCH_GOVERNANCE.md and docs/AGENT_WORKFLOW.md.
2. Confirm the protocol and gate criteria are frozen and versioned.
3. Confirm the environment record is current.
4. Confirm the run is CPU-only and contains no neural training.
5. Obtain explicit human authorization recorded in the run log.

If any item is unclear, stop.
