---
name: algorithm-oracle
description: >-
  Use when implementing, reviewing, or testing the exact BFS and
  Bellman-Ford references. Enforces synchronous semantics, explicit
  unreachable states, intermediate-state records, predecessor validity,
  tie handling, permutation equivariance, and independent NetworkX checks.
metadata:
  author: NeuralExtrapolate
  version: "0.1.0"
  scope: project
user-invocable: true
---

# Algorithm Oracle

## When to use

Use for any change to the reference graph representation, synchronous BFS,
synchronous Bellman-Ford, predecessor certificates, convergence accounting, or
their tests.

## Required interface

Every run must expose:

- the source and initial state;
- every productive intermediate state;
- final distances and reachability;
- convergence status, stop reason, executed rounds, productive rounds, and
  distance updates;
- the algorithmic depth in edge traversals;
- selected predecessors and the full set of valid predecessors;
- explicit unreachable handling: distance +infinity, reachable false,
  predecessor -1, empty valid-predecessor set.

## Semantic invariants

1. BFS processes one unweighted level per productive round.
2. Bellman-Ford updates every node from the previous distance vector only
   (Jacobi synchrony), not from partially updated values in the same round.
3. Bellman-Ford accepts strictly positive integer weights in Phase 0.
4. Distances are monotone non-increasing in Bellman-Ford.
5. Every selected predecessor realises the node's shortest distance and lies on
   a chain to the source.
6. The full valid-predecessor set is complete, not just one tie-break choice.
7. The selected predecessor may be label-dependent. Do not claim that the
   selected id is permutation-equivariant. Claim equivariance only for the
   set-valued certificate and distances.
8. A reachable non-source node always has at least one valid predecessor.
9. The final no-change Bellman-Ford round and the final empty BFS expansion are
   executed convergence checks. Report both executed and productive rounds so
   they cannot be confused with depth.
10. Source-only graphs have depth zero.

## Required tests

- hand-written path, cycle, tree, grid, disconnected graph, isolated node;
- multiple equal shortest paths, including a weighted tie;
- unreachable nodes;
- intermediate states against an independent reference;
- final distances against NetworkX BFS and Bellman-Ford;
- predecessor validity and completeness;
- permutation of node labels: distances and valid-predecessor sets transform
  exactly; graph-level statistics are invariant;
- determinism: repeated runs and repeated serialisation are identical;
- invalid source, negative/zero weight, self-loop, duplicate arc rejection.

## Procedure

1. Write the invariant and a failing test before changing implementation.
2. Keep the graph sparse; do not add a dense adjacency matrix.
3. Cross-validate against NetworkX on all test graphs, with explicit handling
   for NetworkX omitting unreachable nodes.
4. If a tie-break is needed for serialisation, document it separately from the
   mathematical certificate.
5. Report test names, exit status, and mismatches. Never report a scaffold as
   validated.

## Stop conditions

Stop if:

- intermediate-state correctness is asserted without an independent check;
- the implementation uses asynchronous relaxation while claiming synchronous
  Bellman-Ford;
- unreachable nodes are silently dropped from metrics;
- permutation equivariance is claimed for a label-dependent tie-break;
- a test is deleted or weakened to obtain a pass.
