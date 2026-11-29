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
