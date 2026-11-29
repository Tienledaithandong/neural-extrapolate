---
name: mathematical-review
description: >-
  Use when defining quantities, deriving bounds, checking proofs, or making
  complexity and convergence claims. Requires explicit assumptions, boundary
  cases, independent verification, and labels for theorems, conjectures, and
  empirical regularities.
metadata:
  author: NeuralExtrapolate
  version: "0.1.0"
  scope: project
user-invocable: true
---

# Mathematical Review

## When to use

Use for definitions of depth, local error, topology, stability, convergence,
complexity, or any claimed bound or proof.

## Procedure

1. Write definitions with domains: graph class, weighted or unweighted,
   directed or undirected, source choice, tie handling, reachability.
2. List every assumption. Distinguish necessary assumptions from convenient
   ones.
3. Check boundary cases: empty graph, single node, disconnected graph,
   source-only component, zero productive rounds, ties, parallel edges, and
   strictly positive weights.
4. Derive or verify one step at a time. Do not present a proof sketch as a
   proof.
5. Check quantifiers and constants. State whether a bound is worst-case,
   average-case, or empirical.
6. Seek an independent check: a second derivation, exhaustive small-graph
   enumeration, or a numerical counterexample search.
7. Label the statement as theorem, lemma, proposition, conjecture, hypothesis,
   or empirical observation. A conjecture is not a result.
8. State what the statement does not imply.

## Known Phase 0 facts to audit, not assume

- Synchronous Bellman-Ford with strictly positive weights needs at most n-1
  productive relaxation rounds on an n-node graph.
- BFS convergence depth is the maximum finite unweighted distance from the
  source.
- The final no-change or empty-frontier check can make executed rounds exceed
  productive rounds. Report both.
- A label-dependent predecessor tie-break is not permutation-equivariant; the
  set of valid predecessors can be.

## Stop conditions

Stop if:

- assumptions are missing or contradictory;
- a proof step is asserted but not checked;
- a citation is used to cover a gap it does not cover;
- a conjecture or empirical pattern is called a theorem;
- a claim of novelty is made without a literature review;
- a numerical example is presented as a general proof.

## Outputs

A review note with definitions, assumptions, statement status, proof or
counterexample, boundary cases, and unresolved gaps.
