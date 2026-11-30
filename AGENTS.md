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

This is engineering validation only. No neural model has been trained, no
optimizer step has run, and the project H0-H3 failure hypotheses are untested.
Phase 1A received a conditional scientific GO for protocol correction and
CPU-only implementation/verification. A single D0 dataset build was separately
authorized and attempted; it is NO-GO because an isolated regeneration changed
the constructive matching and content hash. D1/D2/D3 generation, training, GPU
workloads, predictor fitting, and OOD evaluation remain unauthorized. The
reserved OOD-test split remains ungenerated and closed.

A Phase 1A implementation packet is present under `docs/phase1a/`. The
v0.2.0 protocol and its NO-GO evidence are preserved at
`configs/phase1a/proposed_protocol.json`. PA-002 preserves the capacity-aware
v0.3.0 draft and its failed-build evidence at
`configs/phase1a/proposed_protocol_v0.3.0.json`. PA-003 adds the constructive
v0.4.0 candidate at `configs/phase1a/proposed_protocol_v0.4.0.json`
(SHA-256 `76300319c348001e4e6daf0fdbbc5a87e7111a20fb041e786dc744c1bcbcc3a8`);
its status is `d0-no-go-nondeterministic-matching`. See
`docs/phase1a/PA003_CONSTRUCTIVE_ALLOCATION.md` and
`results/phase1a/v0.4.0_d0_decision.json`. The packet contains controls, a
dataset builder, an untrained model, losses, metrics, training infrastructure,
tests, CPU-only synthetic matching evidence, and documentation. The D0 build
produced 12 graphs that passed the symbolic checks, but a separate-process
regeneration selected a different maximum matching, changing one source
assignment and the dataset content hash; the build is preserved as failed
evidence and is not accepted. It contains no accepted formal Phase 1A dataset,
checkpoint from a training run, optimizer-step log, or result. D1/D2/D3
generation, training, GPU workloads, predictor fitting, and OOD evaluation
remain unauthorized. A protocol hash, passing test, or commit is not execution
authorization.

PA-004 freezes candidate v0.4.1 at
`configs/phase1a/proposed_protocol_v0.4.1.json` (SHA-256
`4f0c7e040c04797633cb6b1f0cea92e0083152bcae4330d1cf4e59a9b7d17b09`).
It replaces NetworkX assignment selection with ordered Kuhn matching and
preserves every v0.4.0 dataset, model, training, gate, and OOD constraint. The
candidate is pending human review; it is not a dataset-build or training
authorization. See `docs/phase1a/PA004_DETERMINISTIC_MATCHING.md`.

Current Phase 1A counters: formal dataset builds attempted 1 (D0); accepted
formal datasets 0; accepted formal instances 0; training runs 0; optimizer
steps 0; GPU experiments 0; neural IID evaluations 0; neural diagnostic
evaluations 0; OOD accesses 0. Synthetic capacity probes are recorded
separately in
`results/phase1a/pa002_synthetic_probe.json`,
`results/phase1a/pa003_synthetic_feasibility.json`, and
`results/phase1a/v0.4.1_matching_reproducibility/summary.json` and are not
formal instances.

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
- Phase 1A implementation and CPU-only synthetic verification are authorized
  under the conditional GO. Formal dataset generation, training, GPU
  experiments, and OOD evaluation require a separate explicit authorization
  naming the approved protocol hash and budget.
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
