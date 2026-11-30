# Skill Registry

Verified: 2026-11-30. Project skills are instructions, not executable code.
Downloading a skill repository is not activation.

## 1. Discovery

The DeepAI Code / DSH harness scans, in order:

1. <project>/.dsh/skills (rank 100)
2. <project>/.agents/skills (rank 200)
3. configured custom roots
4. <DSH_HOME>/skills
5. <agents home>/skills

NeuralExtrapolate project skills are stored once, under .dsh/skills. No copies
are kept under .agents/skills. Each skill has a SKILL.md with YAML frontmatter
and a lowercase hyphenated name.

## 2. Project skills

| Name | Path | Purpose | Status |
|---|---|---|---|
| research-governance | .dsh/skills/research-governance/SKILL.md | Phase gates, protocol freeze, authorization, deviations | File-level verified; live loader still not exposed |
| literature-verification | .dsh/skills/literature-verification/SKILL.md | Verify sources and separate claims from evidence | File-level verified; live loader still not exposed |
| algorithm-oracle | .dsh/skills/algorithm-oracle/SKILL.md | Exact BFS/Bellman-Ford references and invariants | Applied in Phase 0 tests and smoke |
| gnn-implementation | .dsh/skills/gnn-implementation/SKILL.md | Future parameter-bounded, sparse GNN implementation | Dormant until Phase 1 authorization |
| experiment-runner | .dsh/skills/experiment-runner/SKILL.md | Reproducible, fail-closed experiment execution | Applied in the Phase 0 smoke runner |
| ood-evaluation | .dsh/skills/ood-evaluation/SKILL.md | Held-out OOD protocol and leakage control | Dormant; OOD split closed |
| mathematical-review | .dsh/skills/mathematical-review/SKILL.md | Assumption, proof, and complexity auditing | Read; no theorem claimed |
| compute-budget | .dsh/skills/compute-budget/SKILL.md | CPU/VRAM/RAM and parameter limits | Applied to the Phase 0 resource gate |

The project skills were not present in the session's startup-fixed skill
catalogue. Their files were read directly. Do not report them as live-loaded.

## 3. External components

External repositories are quarantined under:

    C:LENAMTIENesearchComputational AI foundationexternal-skills

| Component | Disposition | Use in this checkpoint |
|---|---|---|
| Superpowers | Downloaded, not active | Methodology only: writing plans, TDD, systematic debugging, verification. No scripts executed. |
| Ponytail | Downloaded, not active | Minimality review only. No scripts executed. |
| CodeGraph | Downloaded, no MCP tool | Not used. Existing global index is stale and scoped outside this repository. |
| Scientific Agent Skills | Downloaded, not active | Read-only design, NetworkX, writing, and critical-thinking guidance. No scripts executed. |
| Science Superpowers | Not found | Not used. |
| Scientific Coding Skill | Not found | Not used. |

Reading an external skill is not evidence that its software is correct or that
its scripts are safe. Project governance and frozen protocols take precedence.

## 4. Verification checklist

- [x] Skill names match ^[a-z0-9]+(-[a-z0-9]+)*$.
- [x] Every project skill has non-empty name and description frontmatter.
- [x] One canonical project skill directory.
- [x] No third-party scripts copied into the repository.
- [x] No external skill script was executed.
- [x] No skill instructs the agent to install software, train a model, or push.
- [ ] Live loader returns each project skill body. The catalogue is fixed at
      session startup; retest in a new session.

## 5. Invocation rules

- Load a skill before acting when its trigger applies.
- AGENTS.md and frozen protocols take precedence over a skill's convenience
  guidance.
- If a skill conflicts with scientific integrity, stop and escalate.
- Dormant skills (gnn-implementation, ood-evaluation) do not authorize work by
  themselves; human phase authorization is still required.
