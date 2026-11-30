# PA-002: Capacity-Aware Family Allocation Amendment

**Status:** implementation and CPU-only preflight complete; **formal generation
NO-GO pending human review and a new execution authorization**. This document
does not authorize generation, training, GPU work, neural evaluation, or OOD
access.

**Base protocol:** `configs/phase1a/proposed_protocol.json` v0.2.0, SHA-256
`c75b5b68a4a7e990ab56c71f6f1db803ab034ff08fb133dba4c12823b3a2c1c2` (unchanged).

**Amended protocol:** `configs/phase1a/proposed_protocol_v0.3.0.json`, SHA-256
`dd139c6d05d485db8c981d855f7dff52947310087d7214df055943122317d714`.

The v0.3.0 protocol and new evidence files use canonical LF line endings, matching
`.gitattributes`; their hashes are over the exact bytes. The preserved v0.2.0
file retains its historical Windows worktree hash.

**Preserved NO-GO evidence:** `docs/phase1a/DATASET_GENERATION_REPORT.md`,
`results/phase1a/preflight.json`, and `authorization/phase1a_dataset_generation.json`
remain attached to v0.2.0. The v0.2.0 authorization is not reusable.

## 1. Verified root cause and isomorphism policy

The previous allocation was not capacity-aware. `_allocate_families()` assigned
counts by family name and only then did the builder discover that several
families cannot supply enough distinct structures. The duplicate policy in
`src/data/phase1a.py` is:

1. reject an exact `structure_hash()` match, where the hash covers the labeled
   unweighted edge list, node count, and directedness;
2. otherwise reject `nx.is_isomorphic` within the same `(directed, num_nodes)`
   key.

`known_hashes` and `known_by_key` are shared across tiny, train, IID validation,
and development diagnostic, so exact and unlabeled structural duplicates are
rejected globally, including across splits. The source is not part of either
key. All generated weights are 1, so weight is not part of structural
equivalence. Directed and undirected graphs are never compared.

Path and cycle structure is determined solely by `n`; the isomorphism policy
therefore gives only 29 distinct path structures and 29 distinct cycle
structures over the configured `n=4..32` universe. A path is also a valid tree,
so tree sampling can collide with a reserved path structure and must be
rejected. The 4-cycle is shared by cycle, grid, and tie.

The reported NO-GO is confirmed. Additional exact findings:

- With train depth `1..8`, path and cycle have only `n=8..17`, hence only 10
  eligible structures, not 29. Train requested 18 of each.
- With train depth `1..8`, isolated has only `n=8..18`, hence 11 eligible
  structures. Train requested 41.
- Diagnostic grid has only 14 eligible structures; v0.2 requested 15.
- The old train `min_per_family=12` is itself unsatisfiable for path, cycle,
  and isolated even before quota totals: their depth-filtered capacities are
  10, 10, and 11.

## 2. Audit of all 11 families

`Cap` is the number of distinct structures enumerated under the implemented
constructors and the full configured `n=4..32` range. `Tr`, `V`, and `D` are
available structures under the split's node and source-depth constraints.
Stochastic capacities are not claimed as proven.

| Family | Direction | Cap | Tr | V | D | v0.2 T/Tr/V/D | v0.3 T/Tr/V/D | Finding |
|---|---|---:|---:|---:|---:|---|---|---|
| path | undirected | 29 | 10 | 10 | 23 | 1/18/9/15 | 1/4/2/8 | old train 18 > 10; old total 43 > 29 |
| cycle | undirected | 29 | 10 | 10 | 15 | 1/18/9/15 | 1/4/2/6 | old train 18 > 10; old total 43 > 29 |
| isolated | undirected | 29 | 11 | 11 | 22 | 2/41/20/15 | 2/8/2/8 | old train 41 > 11 and val 20 > 11; old total 78 > 29 |
| grid | undirected | 30 | 27 | 27 | 14 | 1/18/9/15 | 1/13/6/8 | old diagnostic 15 > 14; old total 43 > 30 |
| disconnected | undirected | 225 | 170 | 170 | 113 | 2/41/21/15 | 2/32/16/22 | no deterministic capacity conflict; reallocated |
| tie | undirected | 329 | 172 | 172 | 148 | 2/17/8/15 | 2/26/13/22 | no deterministic capacity conflict; reallocated |
| directed_dag | directed | 373 | 199 | 199 | 156 | 2/17/8/15 | 2/22/13/22 | no deterministic capacity conflict; reallocated |
| tree | undirected | stochastic | - | - | - | 1/18/9/15 | 1/39/20/24 | random support large; bounded reachability not proven |
| erdos_renyi | undirected | stochastic | - | - | - | 0/18/9/0 | 0/32/16/0 | random support large; probes only |
| barabasi_albert | undirected | stochastic | - | - | - | 0/17/9/0 | 0/30/15/0 | random support large; probes only |
| watts_strogatz | undirected | stochastic | - | - | - | 0/17/9/0 | 0/30/15/0 | random support large; probes only |

Notes: `Cap` counts structures, not slots. `grid` includes the 4-cycle, which
is also present in cycle and tie; the preflight matching prevents double
assignment. `directed_dag` is never compared with undirected families.
`disconnected` and `isolated` require an unreachable node; `isolated` has the
documented tiny zero-depth exception.

## 3. Candidate quotas: exact conflict

The candidate path/cycle quotas were tiny `1/1`, train `4/4`, validation `2/2`,
diagnostic `8/8`.

Those quotas are **not feasible as written** for two independent reasons:

1. `train.min_per_family=12` and `validation_iid.min_per_family=6` reject
   train 4 and validation 2 before structural capacity is considered.
2. Raising them to the old minima is impossible for path/cycle: train 12 alone
   exceeds the 10 depth-eligible structures, and train 12 + validation 6
   exceeds the same 10-structure pool.

The smallest compliant field change found was to set train `min_per_family=4`
and validation `min_per_family=2`, exactly the candidate floors. This is a
coverage-floor change, not a graph-family distribution change; every family
still has positive train and validation representation, and all other quotas
remain well above those floors.

One further bounded-rejection conflict was found. Diagnostic cycle 8 passed
the structural count (15 structures) but failed in 3 of 5 independent
synthetic runs at ordinal 6 or 7: target-depth fallback consumed the high-`n`
cycles needed by target 15 or 16, then exhausted the 100-attempt rejection
limit with exact duplicates. Diagnostic cycle was reduced to 6 and the two
slots were moved to diagnostic tree. Diagnostic path 8 passed 5/5 stress runs.

## 4. New allocation

| Split | path | cycle | tree | grid | ER | BA | WS | disconnected | isolated | tie | DAG | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tiny | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 2 | 2 | 2 | 2 | 12 |
| Train | 4 | 4 | 39 | 13 | 32 | 30 | 30 | 32 | 8 | 26 | 22 | 240 |
| IID validation | 2 | 2 | 20 | 6 | 16 | 15 | 15 | 16 | 2 | 13 | 13 | 120 |
| Development diagnostic | 8 | 6 | 24 | 8 | 0 | 0 | 0 | 22 | 8 | 22 | 22 | 120 |
| **Total** | **15** | **13** | **84** | **28** | **48** | **45** | **45** | **72** | **20** | **63** | **59** | **492** |

Deterministic slots total 270; stochastic slots total 222. Per-family totals
are below the global capacities, and the cross-split matching passes. The
stochastic totals are not certified by the deterministic matching.

## 5. Capacity-aware preflight

`capacity_preflight(protocol, fixture=False)` runs before any split generation.
It:

- enumerates every deterministic structure over the configured universe;
- computes source-depth, outgoing-arc, and unreachable-node eligibility per
  split, including target-specific tie/disconnected/DAG structures;
- matches all deterministic slots simultaneously, so shared structures such as
  the 4-cycle and cross-split duplicates cannot be double-counted;
- fails closed on quota totals, family minima, depth-range incompatibility,
  missing capacity, and simultaneous matching shortfall;
- does not read or consume any registered formal seed stream.

Evidence: `results/phase1a/pa002_capacity_preflight.json` (SHA-256
`31caf4dace52a8e6151ec12ca0f507d84eb4a4b5b969853487df22d57e5167ae`).

Result against the candidate v0.3.0 file: `necessary_checks_passed`; 270 of 270
deterministic slots matched; shared structures `cycle|grid=1`, `cycle|tie=1`,
`grid|tie=1`; no stochastic proof. The v0.2.0 file causes a preflight failure
at train path 18 (only 10 eligible).

The preflight is necessary, not sufficient. It cannot prove that random
node/dimension selection, target-depth fallback, global cross-family
competition, or bounded rejection will succeed for every family.

## 6. Independent synthetic probes

These are **not** formal dataset instances and are not retained as graph
arrays. Each family/split was probed independently with an explicit
non-registered seed, one family at a time; 38 cases totalling 492 accepted
graphs passed for the final quotas. Evidence:
`results/phase1a/pa002_synthetic_probe.json` (SHA-256
`16d87e354b88226a89eda5d31c70bd6fb1f4a901753734459eb3cf65a4b1a846`).

The same file records the cycle diagnostic-8 stress test: 2/5 seeds passed,
3/5 failed at ordinal 6 or 7 with 100-104 exact-duplicate rejections. This is
the evidence for reducing diagnostic cycle to 6.

Probe limitations: cross-family duplicate competition was not exercised; tree
probes did not reserve path structures; the probes do not certify formal seed
streams or the complete builder.

## 7. Tests and static analysis

- `python -m pytest -q`: 75 passed (includes 12 focused capacity tests).
- `python -m ruff check src tests experiments`: all checks passed.
- `python -m mypy src`: success, 23 source files (with
  `explicit_package_bases=true` added to `pyproject.toml`).
- Phase 0 hashes re-verified unchanged:

| Artifact | SHA-256 |
|---|---|
| `configs/phase0_protocol.json` | `049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569` |
| `results/phase0/pilot/inputs.npz` | `75bf96015aadac127f45fe007e8b839e0ebf1c7c10cb1e4b07891cfca14ae8e6` |
| `results/phase0/pilot/targets.npz` | `00e0a8d59e6e1a1e8cfb5d95647f5bf310820ff185a22fb363bd26b8f0a2c979` |
| `results/phase0/pilot/manifest.json` | `db794ad33a22149d18cb97da9e8dd8943c5fdd107a7991cdf5188d3afd009fdf` |
| `results/phase0/pilot/metrics.json` | `29de5bbbb3391c914353fd62f72cd0b3153cc2ded42f3e3bc4a7f02a27d0c1fc` |
| `results/phase0/pilot/run_manifest.json` | `ed2b14954ad9a5bddb2c32629ef39ca42c7ef1ae4844e61ea803cf35e274ac74` |
| Phase 0 dataset content | `1e091f42f98f11dcf2bd9351d7364c8e70df9cc31dc106207eaacec964c2febf` |

## 8. Changed fields from v0.2.0

| Field | v0.2.0 | v0.3.0 |
|---|---|---|
| `version` | `0.2.0` | `0.3.0` |
| `dataset.train.min_per_family` | 12 | 4 |
| `dataset.validation_iid.min_per_family` | 6 | 2 |
| `dataset.family_allocations` | absent | explicit four-split table |
| `amendment` | PA-001 | PA-002, with PA-001 retained under `previous_amendment` |
| `next_commands` | v0.2.0 paths | v0.3.0 config and output paths |

Unchanged: graph-family list, node ranges, depth ranges, counts, total 492,
architecture and 42,498 parameters, master/build seeds, losses, metrics,
G5/G6/G7, six-run budget, authorization false, and OOD closure. Tiny
allocations are unchanged in value; they are now explicit.

## 9. Remaining uncertainties

- Stochastic reachability is supported only by independent probes, not proof.
- The probe does not exercise global cross-family duplicate competition; the
  deterministic matching does, but tree/path and stochastic paths remain
  empirical.
- The train/validation `min_per_family` reduction is a scientific coverage
  decision that needs human review, not an automatic consequence.
- Diagnostic cycle 6 passed 5/5 stress seeds; another seed could still fail.
- No formal seed stream has been consumed. A v0.3.0 execution authorization
  must name the new protocol hash and budget.

## 10. Decision, counters, and next command

**CPU capacity preflight:** PASS. **Formal generation:** NO-GO. This checkpoint
stops for human review of PA-002 and the v0.3.0 protocol hash.

Counters at this checkpoint: formal datasets generated 0; accepted formal
instances 0; training runs 0; optimizer steps 0; GPU experiments 0; neural IID
evaluations 0; neural diagnostic evaluations 0; OOD accesses 0. Synthetic
per-family probes are reported separately above and produced no formal
artifact.

Proposed generation command, **not executed**:

```text
python experiments/phase1a/build_dataset.py --config configs/phase1a/proposed_protocol_v0.3.0.json --output data/phase1a/v0.3.0 --authorization <authorization-v0.3.0.json>
```

A new authorization naming `dd139c6d05d485db8c981d855f7dff52947310087d7214df055943122317d714`
is required. The v0.2.0 authorization is historical evidence and must not be
used.
