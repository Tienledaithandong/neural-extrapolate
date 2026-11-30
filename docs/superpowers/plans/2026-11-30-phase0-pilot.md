# Phase 0 Pilot Implementation Plan

> **For agentic workers:** Follow this plan task-by-task. Steps use checkbox syntax for tracking. Do not train a model or open the reserved OOD split.

**Goal:** Produce a validated, CPU-only Phase 0 pilot that proves the exact BFS and Bellman-Ford references, graph generators, leakage-separated dataset, and smoke harness are correct enough to support a later Phase 1 decision.

**Architecture:** Deterministic sparse graph generators feed a compact NPZ dataset with graph inputs separated from algorithm targets. Exact synchronous references are cross-checked against NetworkX, predecessor certificates, permutation equivariance, and repeatability. A single smoke entry point applies the frozen gates and emits a manifest and metrics.

**Tech Stack:** Python 3.13, NumPy, NetworkX, pytest, JSON/TOML. No PyTorch training, no external APIs.

**Spec:** configs/phase0_protocol.json and docs/RESEARCH_GOVERNANCE.md.

## Global Constraints

- Phase 0 is CPU-only; no optimizer step, model construction, or training.
- Frozen protocol: configs/phase0_protocol.json, SHA-256 049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569.
- Pilot: 38 instances, 11 families, at most 64 nodes, positive integer weights at most 5.
- Reserved train/validation/OOD-test seeds are not generated in Phase 0.
- No package installation or change to the frozen thresholds.
- No push to a remote.

## File Structure

- src/data/generators.py: deterministic graph-family construction.
- src/data/dataset.py: NPZ serialization, content hashing, manifest, duplicate and isomorphism audit.
- src/evaluation/reference.py: NetworkX references, predecessor checks, permutation checks.
- experiments/build_phase0_dataset.py: write the frozen pilot artifacts.
- experiments/run_phase0_smoke.py: apply gates and write run metrics.
- tests/test_graph.py, tests/test_algorithms.py, tests/test_dataset.py: deterministic checks.
- docs/PHASE0_RESULTS.md: outcome and GO/NO-GO.

## Task 1: Exact references and graph validation

- [ ] Write failing tests for CSR construction, directed/undirected validation, BFS depth accounting, Bellman-Ford synchrony, unreachable nodes, tie certificates, invalid inputs, and permutation transformation.
- [ ] Run pytest and inspect every failure.
- [ ] Fix only root causes; keep the sparse interface.
- [ ] Run pytest until green.
- [ ] Commit the reference tests and fixes.

## Task 2: Deterministic generators

- [ ] Write a test that builds every configured family and checks node counts, positive weights, symmetry, source validity, and determinism.
- [ ] Implement only the configured families.
- [ ] Build the same instance twice and compare structure and weights.
- [ ] Run the generator tests.

## Task 3: Leakage-separated dataset

- [ ] Write a test that writes a two-instance dataset to a temporary directory, reloads it, checks input/target key separation, and compares every target to a fresh exact run.
- [ ] Implement the NPZ writer, content hash, manifest, split policy, and audit fields.
- [ ] Add exact-duplicate and isomorphism reporting.
- [ ] Run the dataset tests.

## Task 4: Frozen smoke

- [ ] Build all 38 pilot instances.
- [ ] Compare BFS and Bellman-Ford distances and reachability with NetworkX.
- [ ] Validate predecessor completeness, validity, convergence, and permutation equivariance.
- [ ] Rebuild the dataset and compare content hashes.
- [ ] Apply every frozen gate, including the 120 s wall and 256 MiB traced-memory limits.
- [ ] Write manifest.json and metrics.json; exit nonzero on any failed gate.

## Task 5: Reporting and commit

- [ ] Write docs/PHASE0_RESULTS.md from the actual metrics only.
- [ ] State GO only if all gates pass; otherwise NO-GO and preserve failures.
- [ ] Update README, limitations, literature overlap, and the next experiment.
- [ ] Run the final verification commands and commit without pushing.
