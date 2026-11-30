# Tests

Run from the repository root:

    python -m pytest -q
    python -m ruff check src tests experiments
    python -m mypy --explicit-package-bases src

The suite covers graph validation, synchronous BFS and Bellman-Ford accounting,
unreachable nodes, tie certificates, permutation equivariance, NetworkX
references, generators, dataset key separation, and deterministic rebuilds.

Property-based tests remain blocked until Hypothesis is reviewed and approved.
