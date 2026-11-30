# Phase 1A Mathematical Foundation

Status: proposed planning document; pending human approval.
Scope: synchronous breadth-first search (BFS) on finite sparse graphs.
Companion documents: `BASELINE_SPECIFICATION.md`, `EVALUATION_PROTOCOL.md`.

This document separates four things that are often conflated:

1. the exact BFS reference;
2. a zero-parameter exact message-passing control;
3. an architectural expressivity statement about that control;
4. a learnability claim about a trainable GRU-based model.

Only items 1 and 2 are mathematical objects. Item 3 is limited to the
control. Item 4 is an empirical hypothesis and is not proved here.

## 1. Graph and neighborhood conventions

Let `G = (V, E)` be a finite simple directed graph with `n = |V|` and
`m = |E|`. An arc `(u, v)` is directed from `u` to `v`. Undirected graphs
are stored as paired directed arcs, exactly as in Phase 0. Self-loops are
not used.

For a node `v`, the incoming neighborhood is

```text
N^-(v) = { u in V : (u, v) in E }.
```

BFS information flows along arc direction: a reached `u` can reach `v`
only when `(u, v)` is an arc. This matches Phase 0, where `edge_index[0]`
is the source and `edge_index[1]` is the destination. No reverse edges are
added silently.

There is exactly one source `s`. BFS is unweighted. Edge weights are
ignored for this task. The graph may be disconnected, so some nodes may
remain unreachable.

## 2. Exact synchronous recurrence

Use discrete rounds `t = 0, 1, 2, ...`. Let `d_v(t)` be the exact
unweighted distance from `s` to `v` using at most `t` arcs, with `inf`
meaning no such path. Initialize

```text
d_s(0) = 0
d_v(0) = inf    for v != s
```

and apply

```text
d_v(t+1) = min( d_v(t), 1 + min_{u in N^-(v)} d_u(t) ).
```

The inner minimum over an empty set is `inf`. The `d_v(t)` term is
persistence: a node already reached at round `t` stays reached.

Equivalently, define the Boolean reachability state

```text
r_v(t) = 1 if d_v(t) < inf else 0.
```

Then the recurrence requested in the Phase 1A brief is

```text
r_v(t+1) = max( r_v(t), max_{u in N^-(v)} r_u(t) ).
```

The outer maximum over an empty set is `0`; the inner maximum over an
empty set is also `0`. Because the state is Boolean, `max` is logical OR.

The two recurrences are not interchangeable as complete BFS models.
The terminal reachability state `r(T)` alone does not encode distance or
first-reach time. The full trajectory does: the first round at which `r`
changes is the exact distance. The min-plus recurrence instead propagates
distances directly. A first-reach readout from the MAX trajectory is
therefore a legitimate exact control; a terminal-state readout is not.

This distinction is a required correction to the shorthand in the Phase 1A
brief, not a change to the BFS oracle.

## 3. Initial state, frontier, convergence, first reach

Define

```text
r_s(0) = 1
r_v(0) = 0    for v != s
f_s(0) = 1
f_v(0) = 0    for v != s
```

where `f` is the frontier. For `t >= 0`,

```text
f_v(t+1) = r_v(t+1) * (1 - r_v(t)).
```

Thus the frontier contains exactly the nodes whose reachability changes
at that round. The source is in the initial frontier at `t = 0`; it is not
a later frontier member.

The first-reach time is

```text
tau(v) = min { t >= 0 : r_v(t) = 1 },
```
or `inf` if `v` is unreachable. For a reachable node, `tau(v)` equals its
unweighted distance from `s`.

For a nonempty reachable set, let

```text
D = max { tau(v) : tau(v) < inf }
t_c = min { t >= 1 : r(t) = r(t-1) }.
```

`D` is the BFS depth. `t_c` is the first terminal no-change round. With
this initialization, `t_c = D + 1`. The terminal round is executed and
recorded, matching Phase 0 `num_steps` semantics. For a source with no
outgoing reachable arc, `D = 0` and `t_c = 1`.

The initial state is not a prediction target. Phase 1A gives the model the
source and the exact initial state, and evaluates predictions for rounds
`t = 1, ..., n`.

## 4. Correctness of the recurrences

**Lemma 1 (distance recurrence).** For every `v` and every `t >= 0`,
`d_v(t)` is the minimum number of arcs in a path from `s` to `v` among
paths of length at most `t`, or `inf` if no such path exists.

**Proof.** By induction on `t`. The base case is the initialization. Assume
the statement for `t`. A path of length at most `t+1` either has length at
most `t` (covered by `d_v(t)`) or ends with an arc `(u, v)` and has a prefix
of length at most `t` (covered by `1 + d_u(t)`). Taking the minimum over
all incoming `u` and over persistence gives an upper bound. Conversely,
every finite candidate corresponds to a real path, so the minimum is not
below the true shortest length. The empty minimum is `inf`. QED.

**Corollary 1 (reachability).** `r_v(t) = 1` iff there is a path from `s`
to `v` of length at most `t`. Therefore the terminal reachability set is
exactly the set of nodes reachable from `s`.

**Lemma 2 (max form).** For Boolean `r`, the recurrence
`r_v(t+1) = max(r_v(t), max_{u in N^-(v)} r_u(t))` is equivalent to the
reachability corollary.

**Proof.** `max` of Booleans is OR. A node is reachable in at most `t+1`
arcs iff it was reachable in at most `t` arcs or an in-neighbor was
reachable in at most `t` arcs. The empty maximum is `0`. QED.

**Lemma 3 (frontier).** `f_v(t) = 1` iff `tau(v) = t`. The frontier sets
are disjoint and their union over `t >= 0` is the reachable set.

**Proof.** `f_v(t)` is the positive difference between `r_v(t)` and
`r_v(t-1)`. Reachability is monotone, so the difference is positive exactly
at the first round of reachability. Disjointness follows from uniqueness of
`tau(v)`. QED.

**Proposition 1 (first reach recovers distance).** For every node `v`,
`tau(v) = d(s,v)` when `v` is reachable, and the implementation uses the
integer sentinel `tau(v) = -1` when it is not. Consequently the first-reach
readout of the MAX-REACH trajectory recovers the
exact unweighted BFS distance; the terminal MAX-REACH state alone does not.

**Proof.** If `d(s,v) = k < inf`, Corollary 1 gives `r_v(t) = 0` for `t < k`
and `r_v(t) = 1` for `t >= k`. Thus the first positive round is exactly `k`.
Conversely, if `tau(v) = k`, then `r_v(k) = 1` while `r_v(k-1) = 0`, so a path
of length at most `k` exists and no path of length at most `k-1` exists; the
shortest path length is `k`. If no path exists, the trajectory is never
positive and the sentinel is `-1`. The terminal state is a single Boolean and
is identical for all finite distances once visited, so it cannot recover the
distance. QED.

## 5. Zero-parameter exact message-passing controls

Two controls are required, because reachability and distance are different
objects.

### 5.1 MAX-REACH control

A parameter-free synchronous message-passing procedure:

```text
m_{u -> v}(t) = r_u(t)
a_v(t) = max(0, max_{u in N^-(v)} m_{u -> v}(t))
r_v(t+1) = max(r_v(t), a_v(t))
```

with `r(0)` as in Section 3. This is one local message pass per round,
max aggregation, a persistence term, and no trainable parameters. It
computes the reachability recurrence exactly in finite precision because
every value is Boolean.

### 5.2 MIN-PLUS control

```text
m_{u -> v}(t) = d_u(t)
a_v(t) = min(inf, min_{u in N^-(v)} m_{u -> v}(t))
d_v(t+1) = min(d_v(t), 1 + a_v(t))
```

with `d(0)` as in Section 2 and the convention `1 + inf = inf`. This
computes exact unweighted distances and first-reach times. It is also
parameter-free.

The terminal `MAX-REACH` state cannot by itself distinguish a node at
distance 1 from one at distance 7, because both are a single visited bit.
The **first-reach readout** `tau(v)` does recover the exact distance by
Proposition 1. `MIN-PLUS` is the independent direct distance control and
also recovers first reach. The implementation therefore checks both controls,
including trajectories, frontiers, first-reach values, MIN-PLUS distances,
and terminal rounds, against `run_bfs`; any mismatch is a hard failure.

## 6. What the exact control establishes about expressivity

The MAX-REACH construction establishes that the *reachability kernel* of
synchronous BFS is computable by a local, one-hop, max-aggregating
message-passing computation with shared round structure and persistence.
It is an expressivity witness for that restricted architectural class, not
for an arbitrary neural network.

It does **not** establish that:

- a 64-dimensional GRU-based recurrent MPNN can represent the same
  function after training;
- a trained model will learn the transition from finite data;
- a model will remain correct under free-running rollout;
- a model will extrapolate beyond its training depths or graph families.

The control uses hard Boolean states, exact max/min, unbounded integers,
and a known number of rounds. The learned model uses continuous
activations, finite precision, a latent state, and a fixed rollout budget.
Those are different objects. The control is a diagnostic ceiling and a
correctness check, not evidence that the learned model is expressive
enough.

## 7. Locality and computational depth

One message pass moves information across one arc. After `t` synchronous
rounds, a node can depend only on nodes within directed distance `t` of
itself in the reverse direction of information flow. For a graph with `n`
nodes, a simple path has at most `n - 1` arcs, so `n` executed rounds
suffice to reach the fixed point or the terminal no-change round.

Phase 1A therefore uses the graph-dependent budget `T_max = n`, not the
oracle depth. This is a worst-case structural bound available before
running BFS. It prevents the evaluation from handing the model the oracle
convergence time.

For Phase 0 pilot graphs, the observed maximum BFS depth was 63 and the
maximum executed steps was 64. Phase 1A uses smaller training graphs, but
the budget rule is stated independently of those observations.

## 8. Permutation equivariance

Let `P` be a permutation of node indices, applied to node features and
edge endpoints. The exact MAX-REACH update satisfies

```text
r(PG)(t) = P r(G)(t)
```

because `max` over a set is invariant to the order of the set and the
source indicator is permuted with the nodes. The MIN-PLUS update has the
same property. No node identity, position, or canonical order is used.

The learned baseline has the same structural property if it uses shared
node functions, invariant max aggregation, and no positional encoding.
Numerical max ties can choose different edge representatives without
changing the aggregate value. Phase 1A measures both hard-state mismatch
and floating-point logit error under permutation.

## 9. Directed graphs and unreachable nodes

For a directed arc `(u, v)`, the message travels from `u` to `v`. The
in-neighborhood is used at the destination. A node with an outgoing arc to
a node that cannot reach back is not made reachable by that reverse arc.

Unreachable nodes have `d_v(t) = inf`, `r_v(t) = 0` for all `t`, and
`tau(v) = inf`. In array storage, `tau` uses `-1` as the sentinel and a
separate Boolean `reachable` mask; `-1` is never treated as a real step.
Metrics that average over nodes must use the reachable mask where stated.
The unreachable false-positive rate is reported separately.

## 10. Predecessor ties are out of scope

Phase 0 validated set-valued predecessor certificates. Phase 1A does not
decode predecessors. A selected predecessor is not permutation-
equivariant when several valid predecessors exist, and adding a
single-label predecessor head would create an avoidable tie-label
confound.

The BFS state under study is visited/frontier/first-reach. Predecessor
prediction, if added later, must be set-valued and separately evaluated.
Tie handling in Phase 1A therefore affects only the oracle target
construction, not a learned output.

## 11. Assumptions and limits

- Graphs are finite, simple, and sparse; self-loops are excluded.
- Exactly one source is given; multi-source BFS is out of scope.
- BFS is unweighted; weighted shortest paths are a different task.
- The recurrence is synchronous (Jacobi-style), not asynchronous.
- The exact controls are reference implementations, not learned models.
- The rollout budget `T_max = n` is a structural upper bound, not a claim
  that every model will use all rounds.
- No statement here proves learnability, generalization, or extrapolation.

## 12. Relation to Phase 0

Phase 0 provides the symbolic BFS oracle, exact distances, reachability,
terminal-step accounting, and set-valued predecessor certificates. Phase
1A reuses those semantics and does not modify the frozen Phase 0 code,
protocol, artifacts, or results. The mathematical additions here are the
explicit min-plus control, the frontier/first-reach definitions, and the
separation between exact-control expressivity and learned-model
learnability.
