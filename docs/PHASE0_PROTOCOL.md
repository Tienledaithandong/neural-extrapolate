# Phase 0 Pre-Registered Protocol

Status: FROZEN before execution.
Version: 1.0.0
Frozen: 2026-11-30
Machine-readable source: configs/phase0_protocol.json
SHA-256: 049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569

> Correction 2026-11-30: the Design section previously said "10 families" while
> listing 11 and while the frozen JSON specified 11. This Markdown typo is
> corrected to 11. The machine-readable protocol was not changed, so its hash
> remains 049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569.

## Authorization and boundary

The human researcher authorized Phase 0 CPU-only reference validation, pilot
dataset construction, and an engineering smoke test. Model construction,
training, Phase 1 evaluation, and opening the reserved OOD-test split are not
authorized.

This pilot can establish only that the infrastructure and exact references are
internally consistent and match independent NetworkX references. It cannot
establish the research hypothesis about neural extrapolation, nor can it
estimate a neural scaling law.

## Design

- 38 deterministic graphs across 11 families:
  path, cycle, tree, grid, Erdos-Renyi, Barabasi-Albert, Watts-Strogatz,
  disconnected, isolated-node, tie-heavy, and directed DAG.
- At most 64 nodes. Undirected graphs are stored as paired arcs.
- Edge weights are integers from 1 to 5. Tie graphs use weight 1.
- Each instance records the family, construction parameters, source, seed,
  content hashes, and convergence metadata.
- Graph inputs and algorithm targets are written to separate NPZ files.
- The manifest may contain target summaries for audit only; it is never a model
  input.
- Future train, validation, and OOD-test seeds are reserved but not generated.

## Reference semantics

BFS is a synchronous level expansion. Its executed rounds include one final
empty-frontier expansion, while its depth is the maximum finite unweighted
distance.

Bellman-Ford is synchronous Jacobi relaxation. Its executed rounds include one
final no-change round, while its depth is the number of productive relaxation
rounds. Only strictly positive integer weights are admitted.

Unreachable nodes have distance +infinity, reachable false, selected predecessor
-1, and an empty valid-predecessor set. The full valid-predecessor set is stored.
The selected smallest-id predecessor is a serialization convenience and is not
claimed to be permutation-equivariant.

## Frozen gates

| Gate | Pass condition |
|---|---|
| Algorithm exactness | 0 distance mismatches, 0 reachability mismatches, 0 convergence failures |
| Predecessor integrity | 0 validity or completeness violations |
| Permutation equivariance | 0 distance mismatches and 0 set-valued predecessor mismatches |
| Determinism | 0 array differences when rebuilding the dataset |
| Dataset integrity | exactly 38 instances; 0 exact duplicate structures; completed isomorphism audit; disjoint input/target key sets |
| Resources | wall time <= 120 s; Python traced peak <= 256 MiB |

Decision rule: GO only if every gate passes. Otherwise NO-GO. Thresholds may
not be changed after outcomes are observed. Any correction requires a versioned
amendment, human approval, and a full rerun.
