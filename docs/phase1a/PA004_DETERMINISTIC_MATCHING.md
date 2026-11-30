# PA-004: deterministic ordered maximum matching

Status: candidate protocol v0.4.1 is frozen for human review. It is not an
execution authorization. The failed v0.4.0 D0 build remains preserved at
`data/phase1a/v0.4.0-d0/`; no v0.4.0 artifact was overwritten or accepted.

Candidate: `configs/phase1a/proposed_protocol_v0.4.1.json`
SHA-256: `4f0c7e040c04797633cb6b1f0cea92e0083152bcae4330d1cf4e59a9b7d17b09`
Base: v0.4.0, SHA-256
`76300319c348001e4e6daf0fdbbc5a87e7111a20fb041e786dc744c1bcbcc3a8`

## 1. Observed failure

The single authorized v0.4.0 D0 build passed its in-build symbolic checks but
a separate-process regeneration selected a different maximum matching and
changed one `directed_dag` source assignment and the dataset content hash.
The independent D0 decision is NO-GO. The cause was assignment selection:
NetworkX `bipartite_sets` returns a `set` of top nodes, so Hopcroft-Karp
traversal depends on Python hash randomization when several maximum matchings
exist. Four probe processes produced four different matching hashes.

No dataset, training run, optimizer step, GPU experiment, neural evaluation,
or OOD access is authorized or performed by PA-004.

## 2. Correction

`src/data/phase1a_constructive.py` now selects assignments with an ordered
Kuhn augmenting-path implementation:

- deterministic slots are indexed by their position in the slot specification;
- structural classes are indexed by their final `class_id`;
- each adjacency list contains compatible class indices in ascending order;
- slots are traversed in ascending index order;
- each augmenting-path search visits right vertices in ascending index order;
- no set, dict, or hash-table iteration selects an assignment, and no global
  `PYTHONHASHSEED` setting is required.

NetworkX remains only an independent maximum-cardinality oracle in tests. It
does not provide the canonical assignment.

## 3. Ordering audit

The deterministic boundaries are:

| Boundary | Canonical order |
| --- | --- |
| slots | split order, family allocation order, ordinal |
| structural candidates | deterministic family, node count, parameter, source |
| class representatives | `(directed, num_nodes, structure_hash)` |
| compatibility edges | ascending structural-class id |
| matching traversal | ascending slot index, then ascending class index |
| witness source | `(abs(depth - preferred_depth), depth, source)` |
| witness/matching serialization | slot order |
| reservation serialization | sorted assigned class ids |
| dataset arrays | instance order (the slot order above) |

`StructuralClass.families` is stored as a sorted tuple, and reservations are
enumerated from slots rather than from dictionary insertion order. Graph
eligibility, generator support, sampling streams, sampling seeds, quotas, and
scientific constraints are unchanged from v0.4.0.

## 4. Verification

Focused tests cover empty and disconnected graphs, incomplete matching,
multiple maximum matchings, augmenting-path reassignment, randomized insertion
order, exhaustive cardinality on small graphs, NetworkX cardinality agreement,
concrete witness compatibility, cross-family class uniqueness, and the complete
270-slot matching. Final checks: pytest 94 passed, Ruff passed, Mypy passed
over 39 files.

Five separate processes were run with `PYTHONHASHSEED=0`, `1`, `42`, `123`,
and normal randomization. All five agreed on the slot specification hash,
class order, cardinality 270, assignments, witnesses, matching hash,
reservation hash, and canonical deterministic fields. The staged seven-graph
synthetic D0 materialization has an alternative maximum matching, so its source
and content hashes are sensitive to an assignment change; all five processes
still agreed on those hashes. Evidence is in
`results/phase1a/v0.4.1_matching_reproducibility/`.

## 5. Boundary

This verifies deterministic matching and synthetic materialization only. It
does not accept the failed D0 build, prove full dataset feasibility, or
authorize a new D0/D1/D2/D3 build. A new build requires a separate explicit
authorization naming protocol v0.4.1 and its SHA-256.
