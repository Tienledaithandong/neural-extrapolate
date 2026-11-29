# Skill Registry

Verified: 2026-11-29. Project skills are instructions, not executable code.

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
| research-governance | .dsh/skills/research-governance/SKILL.md | Phase gates, protocol freeze, authorization, deviations | Created; pending live loader check |
| literature-verification | .dsh/skills/literature-verification/SKILL.md | Verify sources and separate claims from evidence | Created; pending live loader check |
| algorithm-oracle | .dsh/skills/algorithm-oracle/SKILL.md | Exact BFS/Bellman-Ford references and invariants | Created; pending live loader check |
| gnn-implementation | .dsh/skills/gnn-implementation/SKILL.md | Future parameter-bounded, sparse GNN implementation | Created; dormant until Phase 1 authorization |
| experiment-runner | .dsh/skills/experiment-runner/SKILL.md | Reproducible, fail-closed experiment execution | Created; pending live loader check |
| ood-evaluation | .dsh/skills/ood-evaluation/SKILL.md | Held-out OOD protocol and leakage control | Created; dormant until Phase 1 |
| mathematical-review | .dsh/skills/mathematical-review/SKILL.md | Assumption, proof, and complexity auditing | Created; pending live loader check |
| compute-budget | .dsh/skills/compute-budget/SKILL.md | CPU/VRAM/RAM and parameter limits | Created; pending live loader check |

## 3. External components

| Component | Disposition | Reason |
|---|---|---|
| Science Superpowers | Unavailable | Not found in inspected roots or session catalogue |
| Superpowers 5.1.3 | Not active, not executed | Staged under a Codex temp plugin directory; not loaded by this harness |
| Ponytail | Unavailable | Not found |
| CodeGraph MCP | Unavailable | CLI 1.6.4 exists, but no MCP tool is exposed and the only index is stale/unscoped |
| Scientific Agent Skills | Unavailable | Not found |
| Scientific Coding Skill | Unavailable | Not found |

The custom project skills do not claim to reproduce these external packages.
They encode only the controls needed for this repository.

## 4. Verification checklist

- [x] Skill names match ^[a-z0-9]+(-[a-z0-9]+)*$.
- [x] Every skill has non-empty name and description frontmatter.
- [x] One canonical project skill directory.
- [x] No third-party scripts copied into the repository.
- [x] No skill instructs the agent to install software, train a model, or push.
- [ ] Live loader returns each skill body. Attempted 2026-11-29:
      research-governance returned unknown because the catalogue was fixed at
      session startup. File-level validation passed. Retest in a new session.

## 5. Invocation rules

- Load a skill before acting when its trigger applies.
- AGENTS.md and frozen protocols take precedence over a skill's convenience
  guidance.
- If a skill conflicts with scientific integrity, stop and escalate.
- Dormant skills (gnn-implementation, ood-evaluation) do not authorize work by
  themselves; human phase authorization is still required.
