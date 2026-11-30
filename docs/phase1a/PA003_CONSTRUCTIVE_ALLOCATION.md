# PA-003: Constructive target-specific dataset allocation

Status: implementation and CPU-only synthetic verification complete. Formal
dataset generation remains unauthorized. Protocol candidate v0.4.0 is frozen
for review, not accepted for execution.

## 1. Root-cause correction

The v0.3.0 builder computed aggregate deterministic capacity (270/270 slots)
but discarded the matching witness and then generated each split with bounded
rejection sampling. Deterministic families therefore competed for structures
inside one split, and target depths were redrawn from rejection-dependent
schedules. The authorized build reached 415 in-memory graphs and failed at
the sixth diagnostic grid slot (depth 12, 100/100 attempts):
`exact_structure_duplicate` 43, `source_depth_unavailable` 31,
`generator_rejected` 26. No artifacts were written or accepted.

That failure proves the v0.3.0 allocation procedure was not constructive for
this target allocation. It does not prove the requested 492-instance dataset
is impossible. PA-003 replaces aggregate capacity with a concrete, globally
unique, target-specific witness per deterministic slot.

## 2. Exact-depth matching

`src/data/phase1a_constructive.py` now:

- builds a deterministic slot specification: slot id, split, family, node
  range, depth interval, exact depths when registered, directedness, source
  eligibility, and generator parameters;
- enumerates every finite deterministic candidate in the registered node
  ranges and computes exact BFS depth for every source;
- deduplicates globally by exact structure hash, then `nx.is_isomorphic`
  within directedness and node count, ignoring split, source, and weights;
- builds a bipartite graph between deterministic slots and globally unique
  structural classes. An edge exists only for a concrete class and source
  witness satisfying the slot's exact depth (when present), interval, and
  source eligibility;
- solves maximum-cardinality matching with
  `networkx.algorithms.bipartite.maximum_matching` and stable slot/class/
  source ordering;
- records the class id, structure hash, graph, source, and actual depth for
  every assignment;
- raises an explicit infeasibility error if any exact requirement is
  unmatched. Exact requirements are never replaced by an interval fallback;
- exposes unmatched slots, per-slot candidate counts, family required/matched
  counts, and slot diagnostics.

The v0.4.0 diagnostic grid slots 0038-0045 have exact singleton depths
9, 10, 11, 12, 13, 14, 15, 16. The depth-12 witness is the 24-node grid with
source 0. The built-in aggregate path is not used by the constructive builder.

## 3. RNG and sampling-protocol change

Target selection is no longer a rejection-history-dependent draw. For
deterministic families it comes from the matched witness. For stochastic
families, the materialized graph's exact BFS depth is recorded as
`target_depth` inside the registered split interval. There is no separate
target-depth schedule draw.

Graph sampling remains bounded and seeded, with a separate domain stream:

```
derive(master, domain + ':sample', ordinal)
```

This is a documented sampling-protocol change from v0.3.0. It changes the
distribution of realized target depths for stochastic families; it does not
weaken any depth, node, source, uniqueness, or quota constraint.

## 4. Reservation and observability

Before any stochastic graph is sampled, all 270 matched deterministic classes
are reserved by exact hash and by `(directed, num_nodes)` isomorphism
bucket. A stochastic collision with a reserved class is rejected and counted.
Prior accepted structures can be registered for staged generation. The CLI
accepts repeatable `--prior-input inputs.npz` files and reconstructs their
graphs. A selected deterministic witness conflicting with a prior accepted
structure is a hard error.

Failure records now include split, slot id, family, family target-depth hint,
candidate n, generator parameters, source eligibility, source, actual depth,
collision category, reserved-collision flag, attempt index, and seed. Attempt
traces are bounded at 100. Final errors include per-slot candidate diagnostics
and family required/matched counts.

## 5. Synthetic feasibility results

Evidence: `results/phase1a/pa003_synthetic_feasibility.json` (SHA-256
`b463acc0e4b64ae19f98242f1295e6b491c3b3a94db6d20431ed681e11886729`).

The probe is CPU-only and in-memory. It wrote no dataset, checkpoint, or
training artifact.

| Milestone | Graphs | Splits | Unique structures | Rejections |
|---|---:|---|---:|---:|
| D0 | 12 | tiny 12 | 12 | 0 |
| D1 | 360 | train 240, validation_iid 120 | 360 | 5 |
| D2 | 120 | development_diagnostic 120 | 120 | 6 |
| D3 | 492 | tiny 12, train 240, validation_iid 120, diagnostic 120 | 492 | 11 |

Matching: 270 required deterministic slots, 270 matched, 1,042 structural
classes enumerated, no unmatched slots, all assigned class ids unique.
D0, D1, and D2 were materialized in stage order with prior accepted structures
registered. D3 was materialized independently from the same frozen matching.
All 492 structure hashes are globally unique.

Exact diagnostic grid witnesses:

| Slot | Depth | n | Source |
|---|---:|---:|---:|
| 0038 | 9 | 18 | 0 |
| 0039 | 10 | 20 | 0 |
| 0040 | 11 | 22 | 0 |
| 0041 | 12 | 24 | 0 |
| 0042 | 13 | 26 | 0 |
| 0043 | 14 | 28 | 0 |
| 0044 | 15 | 30 | 0 |
| 0045 | 16 | 32 | 0 |

These are synthetic feasibility results, not accepted formal instances.

## 6. Staged acceptance

`dataset.staged_acceptance` in the protocol defines:

- D0: 12 tiny graphs; no prerequisite.
- D1: 360 graphs (240 train + 120 validation_iid); requires D0.
- D2: 120 diagnostic graphs; requires D1; diagnostic use only.
- D3: complete 492-graph allocation; requires D0, D1, and D2.

Each milestone must be accepted independently only with frozen slot ids,
targets, allocations, matching cardinality and witnesses, symbolic BFS
controls, deterministic regeneration, global uniqueness with reservations,
prior-structure immutability, and provenance hashes. A passing D0 does not
imply a full dataset or Phase 1A GO; it may support a separately authorized
tiny-overfit feasibility run only. No milestone authorization implies the
next.

## 7. G5/G6/G7 and frozen scientific settings

PA-003 does not alter the model, losses, optimizer, seeds, metrics, gates, or
budgets. The 492 allocation, BFS-MPNN-GRU-64, 42,498 parameters, training
seeds 42/43/44, six-run budget, G5 12/12 tiny, G6 balanced visited accuracy
>= 0.98, G7 autonomous graph-exact first-reach accuracy >= 0.90, and OOD
isolation remain as frozen in v0.3.0. No thresholds were weakened.

## 8. Verification

- full test suite: 89 passed (75 pre-existing + 14 constructive);
- Ruff: pass;
- Mypy strict: pass;
- Phase 0 six hashes and dataset content hash: unchanged and verified;
- protocol SHA-256: `76300319c348001e4e6daf0fdbbc5a87e7111a20fb041e786dc744c1bcbcc3a8`.

Focused constructive tests cover aggregate-success/exact-failure, complete
270-slot matching, witness materialization, depth-12 grid, cross-family
collisions, source-aware slots, reserved stochastic collisions, deterministic
regeneration, explicit infeasibility, staged isolation, authorization/OOD
closure, and an adversarial bipartite fixture where greedy assignment fails
but maximum matching succeeds.

## 9. Formal D0 command (not executed)

```
python experiments/phase1a/build_dataset.py \
  --config configs/phase1a/proposed_protocol_v0.4.0.json \
  --output data/phase1a/v0.4.0-d0 \
  --milestone D0 \
  --authorization authorization/phase1a_dataset_generation_v0.4.0_d0.json
```

The authorization file does not exist. It must be created and approved by the
human researcher and must name the v0.4.0 hash, D0, 12 graphs, and the CPU-only
budget. Do not reuse the consumed v0.3.0 authorization.

## 10. Remaining limitations and blockers

- Matching proves deterministic slot feasibility, not stochastic feasibility
  beyond the bounded synthetic sample.
- Stochastic generation still uses bounded rejection; formal D1/D3 runs must
  demonstrate zero failure under the frozen limit.
- The sampling-distribution change must be accepted as a protocol amendment
  before formal generation.
- D0 acceptance is not full-dataset acceptance.
- Formal dataset generation, training, optimizer steps, GPU work, neural
  evaluation, and OOD access remain unauthorized.

Counters: accepted formal datasets 0; accepted formal instances 0; training
runs 0; optimizer steps 0; GPU experiments 0; neural evaluations 0; OOD
accesses 0.
