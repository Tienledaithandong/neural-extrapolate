# Agent Workflow and Environment Verification

Status: verified 2026-11-29; updated 2026-11-30 after Phase 0.
Scope: what was inspected, what is active, and what remains unavailable.
Installation or download is not activation.

## 1. Operating mode

The active coding agent is DeepAI Code 0.3.54 running the DeepSeek Harness
(DSH) ACP profile. The repository is at:

    C:\LENAMTIEN\research\Computational AI foundation\neural-extrapolate

Phase 0 is complete with a GO for planning. Phase 1 execution is blocked pending
a frozen Phase 1 protocol and explicit human authorization. No neural model has
been trained and the reserved OOD-test split has not been generated.

## 2. Component inventory

| Component | Downloaded/installed? | Active in this session? | Evidence | Compatibility note |
|---|---|---|---|---|
| Science Superpowers | No | No | Not found under inspected roots or catalogue | Cannot be used. |
| Superpowers | Yes, quarantined | No | external-skills/superpowers; read manually | Not loaded by DSH; no scripts executed. |
| Ponytail | Yes, quarantined | No | external-skills/ponytail; read manually | Not loaded by DSH; no scripts executed. |
| CodeGraph | Yes, CLI/repo | No MCP | external-skills/codegraph; no catalogue tool | Existing index is stale and scoped to C:\LENAMTIEN. Not project truth. |
| Scientific Agent Skills | Yes, quarantined | No | external-skills/scientific-agent-skills | Selected docs read; no scripts executed. |
| Scientific Coding Skill | No | No | Not found | Cannot be used. |
| DeepAI Code browser | Available | On demand | deepai_code preview tools | Not used for Phase 0 or external inference. |
| Project skills | Yes | No (startup-fixed) | 8 files at .dsh/skills | Files read directly; live loader did not expose them. |

The harness scans project skills from .dsh/skills (rank 100) and
.agents/skills (rank 200), then user roots. Project skills live once in
.dsh/skills; no duplicate copies are placed in .agents/skills.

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
| PyTorch | 2.11.0+cu128, installed but unused |
| pytest | 9.1.1 |
| SciPy | 1.18.1 (installed; not an approved core dependency) |
| pandas | 3.0.6 (installed; not an approved core dependency) |
| matplotlib | 3.11.1 (installed; not an approved core dependency) |
| ruff | 0.17.3 |
| mypy | 2.4.1 |
| Git | 2.56.0.windows.2 |
| Hypothesis | Absent |
| pytest-cov | Absent |

PyTorch reports a CUDA build, but Phase 0 was CPU-only. The GPU is recorded
only to bound future work. No CUDA operation was used.

## 4. Activation checks performed

1. Interpreter and import check succeeded for NumPy, NetworkX, PyTorch, and
   pytest.
2. Skill discovery roots were inspected. Project discovery is .dsh/skills then
   .agents/skills.
3. MCP resources: deepai_code exposed no CodeGraph resource or tool.
4. CodeGraph was not queried as project truth. Its existing index is stale and
   covers unrelated local code.
5. Model-artifact scan found no .pt, .pth, .ckpt, or .safetensors files before
   Phase 0; the run created none.
6. Python pytest run: 25 passed.
7. Ruff run over src, tests, and experiments: all checks passed.
8. Mypy run with explicit package bases over src: no issues in 16 files.
9. Phase 0 smoke run to results/phase0/pilot: exit 0, 7/7 gates, GO. The run
   imported no torch and made no CUDA call.
10. No package was installed, upgraded, or removed.

## 5. Security considerations

- Third-party skill and plugin content is untrusted. Only methodology was read;
  no script was executed.
- The stale CodeGraph index may contain source from unrelated local projects.
  Do not query or share it as project truth.
- No external inference API, credential, or telemetry path is used by project
  skills.
- Literature retrieval is read-only; URLs and access dates are recorded.
- Do not place credentials in prompts or repository files.
- Do not push to a remote without explicit authorization.

## 6. Compatibility limitations

- Hypothesis is absent, so property-based tests cannot run until a reviewed
  environment change.
- pytest-cov is absent; no coverage claim is made.
- The CodeGraph MCP is unavailable. Repository exploration uses file and search
  tools directly.
- Science Superpowers and Scientific Coding Skill are unavailable.
- Project skills are not proven live-loaded; file contents were used directly.
- One machine and one OS were tested; cross-platform reproducibility is unknown.

## 7. Readiness decision

Environment readiness: PASS for Phase 0; Phase 1 planning is ready.
Phase 1 execution: BLOCKED.
Model training: NOT AUTHORIZED.
OOD-test split: NOT GENERATED, NOT OPENED.

## 8. Next action

Human review of docs/PHASE0_RESULTS.md and RESEARCH_PLAN.md, followed by a
separately frozen Phase 1A protocol and explicit training authorization.
