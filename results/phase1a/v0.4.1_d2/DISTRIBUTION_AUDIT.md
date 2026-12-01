# D2 descriptive distribution audit

Status: **descriptive only**. D2 is a near-OOD development diagnostic split, not an isolated depth intervention.

No p-values or population claims are reported. D1 validation_iid is the primary reference; D1 train is context.

## Coverage

| quantity | D2 | D1 validation_iid | D1 train |
| --- | --- | --- | --- |
| graphs | 120 | 120 | 240 |
| unique structures | 120 | 120 | 240 |
| nodes | 17.90 (10-32) | 16.44 (8-32) | 16.57 (8-32) |
| stored arcs | 33.18 (9-94) | 42.31 (2-192) | 43.03 (4-204) |
| density | 0.11 (0-0) | 0.16 (0-0) | 0.17 (0-1) |
| BFS depth | 10.62 (9-16) | 4.37 (1-8) | 4.42 (1-8) |
| mean total degree | 1.94 (2-3) | 2.35 (0-6) | 2.47 (0-6) |
| unreachable fraction | 0.05 (0-0) | 0.14 (0-1) | 0.14 (0-1) |
| weak components | 1.25 (1-2) | 1.73 (1-13) | 1.56 (1-15) |

## Family allocation

| family | D2 | D1 validation_iid | D1 train |
| --- | --- | --- | --- |
| barabasi_albert | 0 | 15 | 30 |
| cycle | 6 | 2 | 4 |
| directed_dag | 22 | 13 | 22 |
| disconnected | 22 | 16 | 32 |
| erdos_renyi | 0 | 16 | 32 |
| grid | 8 | 6 | 13 |
| isolated | 8 | 2 | 8 |
| path | 8 | 2 | 4 |
| tie | 22 | 13 | 26 |
| tree | 24 | 20 | 39 |
| watts_strogatz | 0 | 15 | 30 |

## Depth and size distributions

D2 depth histogram: {"10": 35, "11": 22, "12": 12, "13": 8, "14": 3, "15": 3, "16": 2, "9": 35}

D1 validation depth histogram: {"1": 5, "2": 13, "3": 26, "4": 22, "5": 22, "6": 15, "7": 9, "8": 8}

## Descriptive contrasts versus D1 validation_iid

| quantity | mean diff (D2-D1) | SMD | Cliff delta | KS D |
| --- | --- | --- | --- | --- |
| nodes | 1.46 | 0.22 | 0.22 | 0.358 |
| arcs | -9.12 | -0.28 | 0.02 | 0.175 |
| density | -0.05 | -0.80 | -0.39 | 0.392 |
| depth | 6.25 | 3.58 | 1.00 | 1.000 |
| mean degree | -0.40 | -0.44 | -0.05 | 0.183 |
| unreachable fraction | -0.08 | -0.44 | -0.07 | 0.208 |
| weak components | -0.48 | -0.34 | -0.03 | 0.092 |

Family total-variation distance: 0.383. Directedness total-variation distance: 0.075.

Exact structure-hash overlap with all D1 graphs: 0 of 120 D2 graphs.

## Caveats

- D2 is a near-OOD development diagnostic split, not a randomized or isolated intervention on BFS depth.
- D2 differs from D1 simultaneously in graph size, depth, family mix, directedness, density, and reachability; no exclusive depth attribution is supported.
- All quantities are descriptive over 120 D2 graphs and 120 D1 validation graphs; no p-values, confidence intervals, or population claims are made.
- Exact structure-hash overlap is a necessary uniqueness check, not a proof of distributional independence.
- The D1 train split is shown for context only and was not used to select D2.
