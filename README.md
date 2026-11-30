# NeuralExtrapolate

Understanding the Computational and Generalization Limits of Graph Neural
Algorithmic Reasoning.

## Current status

The Phase 0 CPU-only pilot is authorized and implemented against a frozen
protocol. Deterministic tests cover the exact references, generators, and
dataset serialization. The formal smoke run and its gate decision are not yet
recorded; do not claim Phase 0 passed until they are.

Read order:

1. AGENTS.md - canonical repository rules.
2. docs/ENVIRONMENT_READINESS.md - verified environment and blockers.
3. docs/RESEARCH_GOVERNANCE.md - phase and gate rules.
4. docs/AGENT_WORKFLOW.md - installed components and activation evidence.
5. docs/SKILL_REGISTRY.md - project and external skills.

## Scope

The eventual research question is whether extrapolation failures of recurrent
graph neural algorithmic reasoners can be predicted by separating computational
depth, local transition error, and graph topology. No such model exists in this
checkpoint.

## Constraints

- Phase 0 is CPU-only.
- No neural training is authorized.
- Future models: fewer than 1,000,000 trainable parameters.
- Sparse graphs, NumPy, NetworkX, PyTorch, pytest.
- No pretrained language models or external inference APIs.
- No remote push without explicit authorization.

## Repository layout

    configs/        frozen configurations (to be added after protocol review)
    docs/           governance, environment, protocols, and reviews
    experiments/    executable Phase 0 entry points
    results/        immutable run artifacts
    src/            algorithms, data, models, training, evaluation, analysis, theory
    tests/          deterministic and property tests
    .dsh/skills/    project-specific agent skills

## Next action

Human review of the environment and governance. The next authorized task is
Phase 0 protocol freeze and reference validation, not model training.
