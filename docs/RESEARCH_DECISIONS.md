# Research Decisions

This is an append-only decision and deviation log. Do not rewrite history.
Corrections are new entries that reference the old one.

## D-001 - Environment review checkpoint, no Phase 0 execution

Date: 2026-11-29

Decision: Complete environment inspection and governance setup only. Phase 0
execution, dataset generation, smoke testing, model construction, and training
are blocked pending human review.

Reason: The human researcher required a disciplined environment review before
Phase 0. The reference scaffold has not been executed or validated, and no
scientific gate has been frozen.

Status: active.

## D-002 - Canonical project skill directory

Date: 2026-11-29

Decision: Store project skills once under .dsh/skills. Do not duplicate them in
.agents/skills or .claude/skills.

Evidence: The installed harness scans .dsh/skills at project rank 100 and
.agents/skills at rank 200. File-level frontmatter validation passed for all
eight skills. The live loader did not see them in the current session because
the catalogue was fixed at startup.

Status: active; retest live loading in a new session.

## D-003 - Do not install or activate unreviewed scientific components

Date: 2026-11-29

Decision: Do not install Science Superpowers, Superpowers, Ponytail, Scientific
Agent Skills, Scientific Coding Skill, or any replacement package. Do not
execute the staged Superpowers scripts.

Reason: Several components are unavailable; Superpowers exists only as a staged
Codex plugin; third-party code is untrusted. The project-owned skills cover the
minimum governance and correctness controls without claiming equivalence.

Status: active.

## D-004 - Do not use the existing CodeGraph index

Date: 2026-11-29

Decision: Do not query, sync, or rebuild the CodeGraph index as part of this
checkpoint.

Reason: No CodeGraph MCP tool is exposed. The existing index is stale, scoped to
C:\LENAMTIEN rather than this repository, built by an older engine, and has a
13.3 GB WAL. The CLI is installed but is not an active project service.

Status: active.

## D-005 - Retain but do not validate-by-implication the algorithm scaffold

Date: 2026-11-29

Decision: Retain the existing src/algorithms scaffold as unvalidated work. Do
not run it, test it, or cite it as correct in this checkpoint.

Reason: Removing reviewed work would lose context; executing it is outside the
authorized environment-review step. A syntax compile is not a correctness test.

Status: active until Phase 0 test work is authorized.

## D-006 - No CLAUDE.md

Date: 2026-11-29

Decision: Do not create CLAUDE.md. AGENTS.md is the canonical rule source.

Reason: Claude Code is not the active harness. A duplicate pointer would add a
second instruction surface without a current consumer. If Claude Code is adopted
later, create a minimal pointer to AGENTS.md rather than a second rule set.

Status: active.

## D-007 - Property-based testing dependency is not approved

Date: 2026-11-29

Decision: Do not install Hypothesis. Deterministic pytest tests remain required;
property-based tests wait for a reviewed environment change.

Reason: The package is absent, and the checkpoint forbids unapproved installs.

Status: active.

## D-008 - Authorize Phase 0 pilot using relevant available skills

Date: 2026-11-30

Decision: Proceed with Phase 0 CPU-only reference validation, deterministic
pilot generation, and an engineering smoke test. Use the existing project
governance skills plus reviewed methodology from the downloaded skill
collections. The frozen protocol is configs/phase0_protocol.json, SHA-256
049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569.

Reason: The human researcher authorized proceeding with Phase 0 using the
skills available and needed for it.

Boundaries: no model construction, no training, no Phase 1 evaluation, no
opening of the reserved OOD-test split, and no remote push. Downloaded
third-party skills are read as methodology; their scripts are not executed.

Status: active.

## D-009 - Correct protocol Markdown family count without changing the frozen protocol

Date: 2026-11-30

Decision: Correct the Markdown protocol's "10 families" typo to "11 families".
The machine-readable protocol remains unchanged at SHA-256
049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569.

Reason: The list and the frozen JSON both contain 11 families. The Markdown
typo was discovered before the formal run and corrected before execution.

Evidence: docs/PHASE0_PROTOCOL.md correction note; configs/phase0_protocol.json
family count.

Impact: Documentation only. No data, gate, seed, or threshold changed. No rerun
was required because the formal run had not started.

Status: complete.

## D-010 - Phase 0 pilot GO for Phase 1 planning only

Date: 2026-11-30

Decision: Record the Phase 0 pilot as GO for Phase 1 planning. All seven frozen
gates passed on 38 instances. This does not authorize training, Phase 1
execution, or opening the reserved OOD-test split.

Reason: The formal run at source commit
73c9bd42bd441b945229f4bb5739e322b679f989 produced metrics.json with
all_gates_passed true and failed_gates empty.

Evidence: results/phase0/pilot/metrics.json and run_manifest.json;
docs/PHASE0_RESULTS.md. Key measurements: 0 exactness and predecessor
violations, 0 permutation mismatches over 1,267 nodes, 0 rebuild array
mismatches, 1.875969 s wall time, and 3,813,275 bytes Python traced peak.

Boundaries: The pilot establishes engineering consistency only. It contains no
neural model and no hypothesis test. It does not establish that depth, local
transition error, or topology predicts neural extrapolation failure.

Supersedes: D-005 for the tested exact-reference scope only. D-001 remains a
historical record of the pre-authorization state.

Status: active; Phase 1 planning authorized, Phase 1 execution not authorized.

## D-011 - Quarantine downloaded external skill repositories

Date: 2026-11-30

Decision: Treat the downloaded Superpowers, Ponytail, CodeGraph, and Scientific
Agent Skills repositories under
C:\LENAMTIEN\research\Computational AI foundation\external-skills as read-only
methodology sources. Do not copy them into .dsh/skills, activate them in the
harness, install their dependencies, or execute their scripts.

Reason: The human requested the repositories be downloaded, but downloading is
not scientific validation or harness activation. Third-party code remains
untrusted.

Evidence: docs/SKILL_REGISTRY.md and docs/AGENT_WORKFLOW.md record the
quarantine and the specific methodology read. The formal Phase 0 run imported
no third-party skill code.

Impact: No project skill was replaced. Project governance and frozen protocols
take precedence over external guidance.

Status: active.
## D-012 - Phase 0 mechanical GO is a recommendation, not human acceptance

Date: 2026-11-30

Decision: Treat the smoke runner's GO, metrics.json decision, and D-010 as the
mechanical result of the frozen gates. Human acceptance is still required
before Phase 1 is treated as authorized.

Reason: Research governance assigns gate approval to the human researcher, not
to the agent or the runner. The run can decide PASS/FAIL mechanically; it
cannot self-approve a phase transition.

Impact: Phase 1A planning may be prepared as a proposal. No training, Phase 1
execution, or OOD-test generation is authorized.

Status: active.

## D-013 - Phase 1A planning packet: BFS first, exact controls, no execution

Date: 2026-11-30

Decision: Prepare a Phase 1A scientific planning packet for one small BFS
reasoner. BFS is the primary task; neural Bellman-Ford is deferred. The packet
requires both a zero-parameter MAX-REACH control for reachability and a
zero-parameter MIN-PLUS control for distance and first-reach time. It uses an
explicit visited/frontier/source state, a 42,498-parameter BFS-MPNN-GRU-64,
graph-grouped splits, and graph-level failure predictors. Its status is
proposed-pending-human-approval.

Reason: The earlier plan conflated reachability with distance, assumed an
oracle hidden state that does not exist, and described node/timestep rows as
independent samples. The packet corrects those points without changing any
frozen Phase 0 artifact. It also narrows the first experiment so that a
negative result is interpretable.

Evidence: docs/phase1a/PHASE1A_RESEARCH_PLAN.md and companion documents;
configs/phase1a/proposed_protocol.json, SHA-256
2761d59dc070d755aed19113a3bcdeb709308eda14b5af041bfb8d8a597df80a.

Boundaries: No Phase 1A dataset, model, checkpoint, training run, GPU
experiment, or OOD evaluation is authorized. Authorized training runs: 0.
The 98%/90% gates are proposed, not calibrated. A protocol hash is not
authorization.

Status: historical; superseded by D-014 for implementation and execution status.

## D-014 - Phase 1A conditional GO: implementation only, execution still closed

Date: 2026-11-30

Decision: Accept the Phase 1A review's conditional scientific GO for protocol
correction, CPU-only implementation, and lightweight synthetic verification.
Protocol v0.2.0 records amendment PA-001, covering all seven review findings.
Formal dataset
generation, optimizer steps, neural training, GPU workloads, predictor fitting,
and OOD access remain unauthorized. The packet status is
`proposed-pending-execution-approval`.

Reason: The review found scientific defects in the planned first-reach
control claim, prediction-representation accounting, diagnostic naming,
multi-seed gate reporting, predictor nomenclature and preprocessing, and
reproducibility scope. Implementation is needed to test those corrections
mechanically, but implementation is not execution authorization.

Evidence: docs/phase1a/PROTOCOL_AMENDMENT_001.md; `pytest` CPU suite; Ruff and
Mypy results; the untrained model and builders in `src/` and `experiments/`.
Protocol v0.2.0 SHA-256:
`c75b5b68a4a7e990ab56c71f6f1db803ab034ff08fb133dba4c12823b3a2c1c2`.
No formal dataset, training run, optimizer-step log, or result exists.

Boundaries: formal datasets generated 0; training runs 0; optimizer steps 0;
GPU experiments 0; OOD accesses 0. The v0.1.0 hash and historical planning
record are preserved. Any execution requires a new explicit authorization
naming the v0.2.0 hash and budget.

Status: active; implementation complete for this authorization, execution
pending.

## Deviation template

- ID and date:
- Operator:
- Affected protocol or run:
- What happened:
- Evidence:
- Impact:
- Corrective action:
- Rerun required: yes/no
- Human approval:
