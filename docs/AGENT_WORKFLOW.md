# Agent Workflow and Environment Verification

Status: verified 2026-11-29 for the NeuralExtrapolate repository.
Scope: this document records what was inspected, what is actually active, and
what remains unavailable. Installation alone is not treated as activation.

## 1. Operating mode

The active coding agent is DeepAI Code 0.3.54 running the DeepSeek Harness
(DSH) ACP profile. The repository is at:

    C:\LENAMTIEN\research\Computational AI foundation\neural-extrapolate

The current phase is environment setup. Phase 0 execution is blocked pending
explicit human review. No smoke test, pilot dataset, neural model, or training
run has been executed.

## 2. Component inventory

| Component | Installed? | Active in this session? | Version / evidence | Compatibility note |
|---|---|---|---|---|
| Science Superpowers | Not found | No | No matching skill/plugin under inspected roots; not in session skill catalogue | Cannot be used. Custom governance skills provide the minimum pre-registration controls. |
| Superpowers | Staged only | No | 5.1.3 at C:\Users\Lenovo\.codex\.tmp\plugins\plugins\superpowers | Third-party bundle is not loaded by DeepAI Code and was not executed. Do not copy or run its scripts without review. |
| Ponytail | Not found | No | No matching skill/plugin under inspected roots | Unavailable. Minimality is enforced by repository rules instead. |
| CodeGraph MCP | CLI only | No MCP | CLI 1.6.4; no CodeGraph tool in catalogue; deepai_code MCP lists zero resources | Existing index is stale and scoped to C:\LENAMTIEN, not this repository. Do not sync the 13 GB WAL index. |
| Scientific Agent Skills | Not found | No | Not in session skill catalogue or inspected skill roots | Unavailable. Literature, statistics, design, and writing checks are written into project skills. |
| Scientific Coding Skill | Not found | No | Not in session skill catalogue or inspected skill roots | Unavailable. Correctness rules are written into algorithm-oracle and experiment-runner. |
| DeepAI Code collaborative browser | Yes | Available on demand | deepai_code MCP preview tools | Not needed for Phase 0; do not use for external inference or data exfiltration. |
| Project skills | Yes | No (pending new session) | 8 files at .dsh/skills; YAML validated | Discovery path verified from the harness bundle. The live loader did not see them in the startup-fixed catalogue. |

The harness scans project skills from .dsh/skills (rank 100) and
.agents/skills (rank 200), then user roots. Project skills therefore live in
.dsh/skills. No duplicate copies are placed in .agents/skills.

## 3. Runtime and scientific stack

| Item | Verified value |
|---|---|
| OS | Windows 11 Pro, build 10.0.22621 |
| CPU | AMD Ryzen 7 7840H, 8 cores / 16 logical processors |
| RAM | 16,309,932,288 bytes (~15.19 GiB) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB, driver 581.86 |
| Python | 3.13.15, 64-bit |
| NumPy | 2.5.2 |
| NetworkX | 3.6.1 |
| PyTorch | 2.11.0+cu128 |
| pytest | 9.1.1 |
| SciPy | 1.18.1 (installed; not an approved core dependency) |
| pandas | 3.0.6 (installed; not an approved core dependency) |
| matplotlib | 3.11.1 (installed; not an approved core dependency) |
| ruff | 0.17.3 |
| mypy | 2.4.1 |
| setuptools | 84.0.0 |
| Git | 2.56.0.windows.2 |
| Hypothesis | Absent |
| pytest-cov | Absent |

PyTorch reports a CUDA build, but Phase 0 must remain CPU-only. The GPU is
recorded only to bound future work. No CUDA operation was used during this
environment check.

## 4. Activation checks performed

1. Interpreters and imports:
   python -c "import numpy, networkx, torch, pytest; ..."
   succeeded and returned the versions above.
2. Skill discovery roots:
   the harness bundle was inspected for its actual roots and precedence.
   Project discovery is .dsh/skills then .agents/skills.
3. MCP resources:
   list_mcp_resources for deepai_code returned no resources and no templates.
   There is no CodeGraph MCP tool in the catalogue.
4. CodeGraph:
   codegraph --version returned 1.6.4. codegraph status reported a stale index
   built by 1.6.3 for C:\LENAMTIEN, 5,365 files, 59,482 nodes, 119,572 edges,
   a 1,077.87 MB database, a 13,265.70 MB WAL, 4,144 removed files, and 46,478
   unresolved references. It is not a valid index for this repository.
5. Model-artifact scan:
   no .pt, .pth, .ckpt, or .safetensors files were present.
6. Skill loader:
   a direct load of research-governance returned "unknown or no longer available".
   All eight files pass YAML frontmatter and name validation. The session skill
   catalogue is fixed at startup, so live loading must be retested in a new
   session. File presence is not reported as live activation.
7. No package was installed, upgraded, or removed.
8. No experiment or training command was run.

## 5. Security considerations

- Third-party skill and plugin content is untrusted. Superpowers was inspected
  only at the metadata level; none of its scripts were executed.
- The stale CodeGraph index may contain source from unrelated local projects.
  It must not be queried or shared as if it described this repository.
- No external inference API, credential, or telemetry path is used by the
  project skills.
- The project does not request additional sandbox permissions. If a future
  command needs wider access, stop and ask the human researcher.
- Literature retrieval is read-only and must be recorded with URLs and access
  dates. Do not place credentials in prompts or repository files.

## 6. Compatibility limitations

- Hypothesis is absent, so property-based tests cannot be added or run until a
  reviewed environment change. Deterministic pytest tests remain mandatory.
- pytest-cov is absent. Coverage, if required later, needs a reviewed addition.
- The CodeGraph MCP is unavailable. Repository exploration must use the file
  and search tools directly until a scoped index is approved and built.
- Science Superpowers and Scientific Agent Skills are unavailable. Their
  intended controls are approximated by project-owned skills; this is not a
  claim of equivalence.
- The DSH skill catalogue is loaded at session start. Newly written skills may
  require a new session before they appear to the model. Validate with the
  skill loader rather than assuming activation.

## 7. Readiness decision

Environment readiness: CONDITIONAL PASS for human review.
Phase 0 execution: BLOCKED.

The runtime, repository, governance, and project skills are ready for review.
The reference scaffold is unvalidated, no gate configuration is frozen, and no
human authorization for Phase 0 execution has been recorded. Do not run the
pilot or smoke test.

## 8. Next action

Human researcher reviews docs/ENVIRONMENT_READINESS.md and
docs/RESEARCH_GOVERNANCE.md, decides whether the missing scientific components
must be installed, and explicitly authorizes or rejects Phase 0 execution.
