# Repository Tree

Generated 2026-11-30. Cache directories and .git are omitted. External skills
outside the repository are not part of this tree.

    neural-extrapolate/
    |-- .gitattributes
    |-- .gitignore
    |-- AGENTS.md
    |-- README.md
    |-- RESEARCH_PLAN.md
    |-- pyproject.toml
    |-- .dsh/
    |   `-- skills/
    |       |-- algorithm-oracle/SKILL.md
    |       |-- compute-budget/SKILL.md
    |       |-- experiment-runner/SKILL.md
    |       |-- gnn-implementation/SKILL.md
    |       |-- literature-verification/SKILL.md
    |       |-- mathematical-review/SKILL.md
    |       |-- ood-evaluation/SKILL.md
    |       `-- research-governance/SKILL.md
    |-- configs/
    |   |-- README.md
    |   |-- phase0_protocol.json
    |   `-- phase1a/
    |       `-- proposed_protocol.json
    |-- docs/
    |   |-- AGENT_WORKFLOW.md
    |   |-- ENVIRONMENT_READINESS.md
    |   |-- LIMITATIONS.md
    |   |-- LITERATURE_REVIEW.md
    |   |-- PHASE0_PROTOCOL.md
    |   |-- PHASE0_RESULTS.md
    |   |-- REPOSITORY_TREE.md
    |   |-- RESEARCH_DECISIONS.md
    |   |-- RESEARCH_GOVERNANCE.md
    |   |-- SKILL_REGISTRY.md
    |   |-- phase1a/
    |   |   |-- BASELINE_SPECIFICATION.md
    |   |   |-- COMPUTE_BUDGET.md
    |   |   |-- DATA_PROTOCOL.md
    |   |   |-- EVALUATION_PROTOCOL.md
    |   |   |-- FAILURE_PREDICTION_PROTOCOL.md
    |   |   |-- MATHEMATICAL_FOUNDATION.md
    |   |   |-- PHASE1A_RESEARCH_PLAN.md
    |   |   `-- PREREGISTRATION.md
    |   `-- superpowers/
    |       `-- plans/
    |           `-- 2026-11-30-phase0-pilot.md
    |-- experiments/
    |   |-- README.md
    |   |-- build_phase0_dataset.py
    |   `-- run_phase0_smoke.py
    |-- results/
    |   |-- README.md
    |   `-- phase0/
    |       `-- pilot/
    |           |-- inputs.npz
    |           |-- manifest.json
    |           |-- metrics.json
    |           |-- run_manifest.json
    |           `-- targets.npz
    |-- src/
    |   |-- __init__.py
    |   |-- algorithms/
    |   |   |-- __init__.py
    |   |   |-- bellman_ford.py
    |   |   |-- bfs.py
    |   |   |-- common.py
    |   |   |-- graph.py
    |   |   `-- states.py
    |   |-- analysis/__init__.py
    |   |-- data/
    |   |   |-- __init__.py
    |   |   |-- dataset.py
    |   |   `-- generators.py
    |   |-- evaluation/
    |   |   |-- __init__.py
    |   |   `-- reference.py
    |   |-- models/__init__.py
    |   |-- theory/__init__.py
    |   `-- training/__init__.py
    `-- tests/
        |-- README.md
        |-- test_algorithms.py
        |-- test_dataset.py
        |-- test_generators.py
        |-- test_graph.py
        `-- test_reference.py

The src/models, src/training, src/analysis, and src/theory packages are empty
placeholders. No model, training loop, or theory artifact exists. The Phase 1A
files are planning documents only; no Phase 1A dataset, implementation,
checkpoint, or result exists.
