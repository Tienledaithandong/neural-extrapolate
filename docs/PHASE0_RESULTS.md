# Phase 0 Pilot Results

Status: COMPLETE - mechanical GO for Phase 1 planning only; human acceptance
pending.
Date: 2026-11-30
Protocol: neural-extrapolate-phase0, version 1.0.0
Protocol SHA-256: 049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569
Run source commit: 73c9bd42bd441b945229f4bb5739e322b679f989
Artifact directory: results/phase0/pilot

## 1. Decision

All seven frozen gates passed. The runner's mechanical decision is a **GO**
for designing a separately frozen Phase 1 feasibility experiment. This is a
recommendation for human review, not a self-approved phase transition. It is not
evidence for the research hypothesis, does not validate any neural model, and
does not authorize training or opening the reserved OOD-test split.

## 2. What was executed

Command, from a clean worktree:

    python experiments/run_phase0_smoke.py --output results/phase0/pilot

The runner generated 38 graphs, wrote leakage-separated inputs and targets,
executed synchronous BFS and synchronous Bellman-Ford on every instance,
cross-checked both against NetworkX, validated predecessor certificates,
applied one deterministic node permutation per graph, rebuilt the dataset in a
temporary directory, compared every array, and measured wall time and Python
traced peak memory.

The run imported no PyTorch, made no CUDA call, trained no model, and generated
no train, validation, or OOD-test split. The run manifest records
source_worktree_dirty: false.

## 3. Frozen gates

| Gate | Frozen requirement | Observed | Result |
|---|---|---|---|
| Algorithm exactness | 0 distance, reachability, convergence, or structure mismatches | 0 stored distance, 0 NetworkX distance, 0 stored reachability, 0 NetworkX reachability, 0 convergence/metadata, 0 structure | PASS |
| Predecessor integrity | 0 violations | 0 certificate and selected-predecessor violations | PASS |
| Permutation equivariance | 0 mismatches | 0 distance and 0 predecessor-set mismatches over 1,267 nodes | PASS |
| Determinism | 0 rebuild mismatches | 0 array mismatches; content hash reproduced | PASS |
| Dataset integrity | 38 instances, 0 exact duplicates, isomorphism audit complete, disjoint keys | 38 instances; 0 duplicate groups; 0 isomorphic groups; exact input/target keys; no overlap | PASS |
| Resources | wall <= 120 s; traced peak <= 268,435,456 bytes | 1.875969 s; 3,813,275 bytes | PASS |
| Claim boundary | no training; CPU-only | training_authorized false; torch imported false | PASS |

The machine-readable gate report is metrics.json. The run-level environment and
artifact hashes are in run_manifest.json.

## 4. Dataset

| Family | Instances | Node sizes | Max BFS depth | Max Bellman-Ford depth | Directed |
|---|---:|---|---:|---:|---:|
| path | 4 | 8, 16, 32, 64 | 63 | 63 | 0 |
| cycle | 4 | 8, 16, 32, 64 | 32 | 33 | 0 |
| tree | 4 | 8, 16, 32, 64 | 8 | 8 | 0 |
| grid | 4 | 9, 16, 36, 64 | 14 | 14 | 0 |
| Erdos-Renyi | 4 | 16, 32, 64 | 9 | 10 | 0 |
| Barabasi-Albert | 4 | 16, 32, 64 | 3 | 4 | 0 |
| Watts-Strogatz | 4 | 16, 32, 64 | 7 | 10 | 0 |
| disconnected | 3 | 16, 32, 64 | 31 | 31 | 0 |
| isolated-node | 2 | 16, 32 | 30 | 30 | 0 |
| tie-heavy | 2 | 6, 8 | 5 | 5 | 0 |
| directed DAG | 3 | 16, 32, 64 | 31 | 33 | 3 |
| **Total** | **38** | up to 64 | **63** | **63** | **3** |

Totals: 1,267 nodes and 4,050 directed arcs (undirected graphs store two arcs
per edge). Edge weights are integers in [1, 5]. The dataset content hash is
1e091f42f98f11dcf2bd9351d7364c8e70df9cc31dc106207eaacec964c2febf.

The exact duplicate audit found no duplicate structure. NetworkX isomorphism
grouping found no isomorphic group within equal node count and directedness.
This audit is greedy and unweighted; it is not a leakage proof for future
splits.

## 5. Measurements

| Measurement | Value |
|---|---:|
| Instance count | 38 |
| Algorithm executions | 76 |
| Nodes checked by permutation | 1,267 |
| Maximum BFS depth | 63 |
| Maximum Bellman-Ford depth | 63 |
| Maximum executed steps | 64 |
| Unreachable node observations | 120 |
| Predecessor-tie node observations | 444 |
| Wall time | 1.875969 s |
| Python traced peak | 3,813,275 bytes |
| Exact duplicate groups | 0 |
| Isomorphic groups | 0 |

The unreachable and tie counts are observations across both algorithms, not
counts of distinct nodes. They are retained deliberately: they exercise the
required infinity, reachability-mask, and set-valued-certificate paths.

One accounting observation matters for later work: Bellman-Ford distance
updates are not equal to depth. In the largest directed DAG, 150 distance
updates occurred over 33 productive rounds (34 executed rounds including the
terminal no-change round). Computational depth must be defined from productive
rounds or final path length, never from the number of improved labels.

## 6. Artifact hashes

| File | SHA-256 |
|---|---|
| inputs.npz | 75bf96015aadac127f45fe007e8b839e0ebf1c7c10cb1e4b07891cfca14ae8e6 |
| targets.npz | 00e0a8d59e6e1a1e8cfb5d95647f5bf310820ff185a22fb363bd26b8f0a2c979 |
| manifest.json | db794ad33a22149d18cb97da9e8dd8943c5fdd107a7991cdf5188d3afd009fdf |
| metrics.json | 29de5bbbb3391c914353fd62f72cd0b3153cc2ded42f3e3bc4a7f02a27d0c1fc |
| run_manifest.json | ed2b14954ad9a5bddb2c32629ef39ca42c7ef1ae4844e61ea803cf35e274ac74 |

The NPZ file hashes identify these exact containers. They are not the
determinism criterion: ZIP metadata can differ across rebuilds. Determinism is
asserted over the arrays and their content hash, which reproduced exactly.

## 7. Interpretation

The pilot establishes that, for these 38 graphs, the synchronous references
agree with an independent NetworkX implementation, satisfy the frozen
predecessor semantics, are invariant to node relabelling when predecessors are
treated as sets, and serialize deterministically under the recorded conditions.
It also establishes that the frozen pipeline fits comfortably within the CPU
time and traced-memory gates.

The pilot does **not** establish:

- that a neural reasoner will fail or extrapolate on larger graphs;
- that computational depth, local transition error, or topology predicts
  neural failure;
- that the 11 families are representative of any real distribution;
- that the greedy isomorphism audit protects future split boundaries;
- that BFS and Bellman-Ford are sufficient for the broader algorithmic-
  reasoning claim;
- that the reserved OOD-test split is safe to open.

## 8. Next experiment

The next step is a separately pre-registered **Phase 1A feasibility study**, not
a confirmatory OOD test:

1. Freeze a new protocol with a new hash and reserved train/validation seeds
   only. Do not generate or open the OOD-test split.
2. Train one recurrent message-passing reasoner for BFS and one for
   Bellman-Ford, each below 1,000,000 trainable parameters with a measured
   count.
3. Measure graph-level exact match, distance error, reachability error,
   predecessor-set error, and teacher-forced local transition error at every
   recurrent step.
4. Compare depth-only, local-error-only, topology-only, and combined failure
   predictors under graph-grouped validation.
5. Report parameter count, wall time, peak RAM and VRAM, and every failed run.
6. Stop for human review before any OOD-test generation or confirmatory claim.

The detailed design and falsification criteria are in RESEARCH_PLAN.md. Phase 1A
requires explicit human authorization; this Phase 0 GO does not grant it.
