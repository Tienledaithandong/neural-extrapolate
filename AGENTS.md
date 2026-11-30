# AGENTS.md - NeuralExtrapolate repository rules

This file is the canonical repository-level instruction source. Operational
details live in docs/AGENT_WORKFLOW.md, docs/RESEARCH_GOVERNANCE.md,
docs/SKILL_REGISTRY.md, and .dsh/skills/. Do not duplicate conflicting rules
in CLAUDE.md. Claude Code is not the active harness for this project.

## Current status: Phase 0 mechanical GO; D0/D1 accepted; G5 PASS; E004 blocked

The CPU-only Phase 0 pilot passed all seven frozen gates on 38 instances. The
runner's decision is a GO recommendation for Phase 1 planning, not a
self-approved phase transition.
Protocol: configs/phase0_protocol.json (SHA-256
049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569). Formal run
source commit: 73c9bd42bd441b945229f4bb5739e322b679f989. See
docs/PHASE0_RESULTS.md and results/phase0/pilot/metrics.json.

Phase 1A uses the frozen v0.4.1 protocol at
`configs/phase1a/proposed_protocol_v0.4.1.json` (SHA-256
`4f0c7e040c04797633cb6b1f0cea92e0083152bcae4330d1cf4e59a9b7d17b09`).
The accepted D0 milestone is `data/phase1a/v0.4.1-d0` (12 graphs; content
`b40fcab1ce27c1f0124b17896ef12c1234eb8418f0f7f88b76f107f268c08c2d`;
manifest `b111a8ccd93c8685d0e8f835032cc975c17e020f2f08852e17d7c89c5bbf3c8e`).
The accepted D1 milestone is `data/phase1a/v0.4.1-d1` (360 graphs; content
`eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c`;
manifest `e3d68e69f78bca97891883477e459d10d42d89988b89f7f0c22a2004b1ebaf84`).
D1 has 240 train graphs (192 optimization, 48 internal_tune) and 120 held-out
IID validation graphs. Accepted formal D0+D1 instances total 372.
G5 passed 3/3 seeds (12/12 D0 graphs each) in three CPU tiny-overfit runs.

The v0.4.0 D0 failure remains preserved as negative evidence at
`configs/phase1a/proposed_protocol_v0.4.0.json`,
`docs/phase1a/PA003_CONSTRUCTIVE_ALLOCATION.md`, and
`results/phase1a/v0.4.0_d0_decision.json`. PA-004 replaced NetworkX
assignment selection with ordered Kuhn matching.

E004 main training is blocked. The original loader materialized every D1
target array, including the 120 IID graphs, before role selection. The
split-isolated correction is the derived view
`data/phase1a/v0.4.1-d1-train-view` (240 graphs; 192 optimization, 48
internal_tune; no IID, diagnostic, or OOD graphs). Main training may open only
that view and must authorize its content and manifest hashes plus the accepted
D1 parent identity. The view is a projection, not a new dataset: it adds zero
generated graph instances. The generic eager loader remains valid for D0 tiny
data and fails closed when pointed at full D1 for main training; it must not be
used for main training. See `docs/phase1a/D1_TRAIN_VIEW.md` and
`results/phase1a/v0.4.1_d1_train_view/evidence.json`. No E004 authorization has
been created and no E004 run has executed.

D2/D3 generation, formal D1 main training, GPU workloads, predictor fitting,
neural IID/diagnostic evaluation, and OOD access remain unauthorized. The
reserved OOD-test split remains ungenerated and closed. A protocol hash,
passing test, commit, or view extraction is not execution authorization.

Current Phase 1A counters: accepted D0 milestones 1; accepted D1 milestones 1;
accepted formal instances 372; new generated graph instances for the training
view 0; training runs 3; optimizer steps 1500; GPU experiments 0; formal neural
IID evaluations 0; formal neural diagnostic evaluations 0; OOD accesses 0;
D2/D3 generations 0; E004 runs 0. Synthetic capacity probes are recorded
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
