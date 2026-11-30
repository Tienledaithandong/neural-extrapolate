# Literature Review

Status: limited, non-systematic review completed 2026-11-30. Five arXiv records
were checked at metadata and abstract level. No full text was read for this
checkpoint, no venue was independently verified, and no citation is approved as
proof of a research claim.

## 1. Search record

- Sources: arXiv abstract pages, accessed 2026-11-30.
- Starting terms: neural algorithmic reasoning, graph neural network
  extrapolation, algorithmic alignment, CLRS benchmark, shortest path,
  out-of-distribution.
- Selection: five directly relevant records, chosen before writing the project
  plan.
- Status scale: verified-metadata (title, authors, date, identifier);
  verified-abstract (metadata plus abstract); verified-full (full text read).
- This review does not establish novelty. A broader search, forward/backward
  citation tracing, and full-text checks are required before any novelty claim.

## 2. Records

### R1. Neural Execution of Graph Algorithms

- Authors: Petar Velickovic, Rex Ying, Matilde Padovano, Raia Hadsell, Charles
  Blundell.
- arXiv: 1910.10593, submitted 2019-10-23.
- URL: https://arxiv.org/abs/1910.10593
- Verification: verified-abstract.
- Claim class: author claim with empirical support.

The authors train GNNs to imitate individual steps of classical graph
algorithms, including parallel BFS and Bellman-Ford, and report positive
transfer between shortest-path and reachability learning. The paper is directly
relevant to stepwise supervision and algorithm-aligned recurrence.

What it does not establish here: it does not test whether computational depth,
local transition error, or topology separately predict failures under
distribution shift, and it does not provide the decomposition this project
plans to test.

### R2. What Can Neural Networks Reason About?

- Authors: Keyulu Xu, Jingling Li, Mozhi Zhang, Simon S. Du,
  Ken-ichi Kawarabayashi, Stefanie Jegelka.
- arXiv: 1905.13211, submitted 2019-05-30.
- URL: https://arxiv.org/abs/1905.13211
- Verification: verified-abstract.
- Claim class: theoretical framework plus supporting experiments.

The paper defines algorithmic alignment and derives a sample-complexity bound
that improves with better alignment between a network's computation structure
and the target algorithm. It treats shortest paths through dynamic programming
as an example.

What it does not establish here: a sample-complexity argument is not a
prediction of which trained model fails on which graph, nor does it separate
depth, local transition error, and topology as empirical predictors.

### R3. The CLRS Algorithmic Reasoning Benchmark

- Authors: Petar Velickovic, Adria Puigdomenech Badia, David Budden, Razvan
  Pascanu, Andrea Banino, Misha Dashevskiy, Raia Hadsell, Charles Blundell.
- arXiv: 2205.15659, submitted 2022-05-31.
- URL: https://arxiv.org/abs/2205.15659
- Verification: verified-abstract.
- Claim class: benchmark and empirical baseline report.

CLRS consolidates algorithmic-reasoning tasks, including graph algorithms, and
evaluates several baselines. It is relevant because it standardizes task
specifications and exposes open challenges.

What it does not establish here: it is an evaluation benchmark, not a study of
the independent contributions of depth, local transition error, and topology to
failure. Its execution model is also not the sparse scalable model used here.

### R4. SALSA-CLRS: A Sparse and Scalable Benchmark for Algorithmic Reasoning

- Authors: Julian Minder, Florian Grotschla, Joel Mathys, Roger Wattenhofer.
- arXiv: 2309.12253, submitted 2023-09-21.
- URL: https://arxiv.org/abs/2309.12253
- Verification: verified-abstract.
- Claim class: benchmark and empirical evaluation.

SALSA-CLRS extends CLRS with sparse representations and scalability in mind,
motivated by the memory and runtime cost of fully connected execution graphs.
It is the closest benchmark-engineering reference for this repository's sparse
stance.

What it does not establish here: scalability of a benchmark is not evidence
about the causes of a particular model's extrapolation failure.

### R5. Graph neural networks extrapolate out-of-distribution for shortest paths

- Authors: Robert R. Nerem, Samantha Chen, Sanjoy Dasgupta, Yusu Wang.
- arXiv: 2503.19173, submitted 2025-03-24.
- URL: https://arxiv.org/abs/2503.19173
- Verification: verified-abstract.
- Claim class: theoretical claim plus supporting experiments.

The authors prove that GNNs trained with a sparsity-regularized loss on a small
set of shortest-path instances can exactly implement Bellman-Ford, with error
O(epsilon), and therefore extrapolate to arbitrary shortest-path instance sizes
under their conditions. Their experiments support the theory.

What it does not establish here: this is the strongest counterpoint to a simple
"depth causes failure" story. It concerns a specific architecture, loss, and
problem under stated conditions. It does not show that trained reasoners always
extrapolate, nor does it test the three-way empirical decomposition proposed
here. Any failure study must explain why its setting differs from these
conditions rather than assume failure is generic.

## 3. Synthesis

The reviewed work establishes that:

- stepwise neural execution of graph algorithms is feasible (R1);
- algorithmic alignment can improve sample complexity (R2);
- standardized and sparse benchmarks exist (R3, R4);
- shortest-path GNNs can, under specific conditions, extrapolate in theory and
  practice (R5).

It does not establish a predictive decomposition of failure into computational
depth, local transition error, and topology. This is a candidate gap for the
project, not a novelty claim. A 2026 systematic search could invalidate it.

## 4. Implications for this project

1. Do not frame the project as "GNNs cannot extrapolate." R5 is direct evidence
   against an unconditional version of that claim.
2. Measure the conditions: architecture, loss, depth distribution, topology
   family, and training range.
3. Treat local transition error as a diagnostic that may be a consequence of
   failure; teacher forcing and temporal ordering must be explicit.
4. Pre-register the decomposition and report null results.
5. Cite R1-R5 only for what their abstracts support until full texts are read.

## 5. Required before a novelty claim

- full-text verification of at least the five records above;
- a dated query log across arXiv, Semantic Scholar, and a proceedings index;
- forward and backward citation tracing from R1-R5;
- a search for failure-prediction, error-decomposition, and OOD-diagnostic work
  outside algorithmic reasoning;
- human review of the resulting gap statement.

Until then, use "candidate gap" or "question", not "first" or "novel".
