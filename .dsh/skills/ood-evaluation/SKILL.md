---
name: ood-evaluation
description: >-
  Dormant until Phase 1. Governs held-out out-of-distribution evaluation that
  separates computational depth, local transition error, and graph topology,
  keeps test data untouched, and prevents post hoc protocol tuning.
metadata:
  author: NeuralExtrapolate
  version: "0.1.0"
  scope: project
user-invocable: true
---

# OOD Evaluation

## Authorization gate

Neural OOD evaluation is dormant until Phase 1 is authorized. Phase 0 may use
this skill only for split design and leakage audits, without training models or
opening held-out OOD/test data for model selection.

## Design requirements

Define OOD axes before seeing outcomes:

- size: node count outside the training range;
- depth: BFS or Bellman-Ford convergence depth outside the training range;
- topology: family, degree distribution, bottlenecks, cycles, or community
  structure outside the training distribution;
- local transition error: stepwise deviation from the reference trajectory.

Keep these factors separable in the design. If size, depth, and topology are
confounded, report that the experiment cannot attribute failure to one factor.

Split by graph family and generation seed. Detect exact duplicates; audit
isomorphism leakage. Do not claim that exact-duplicate removal eliminates
structural leakage.

## Required controls

- training, validation, and test generators use disjoint seeds;
- test data are unopened during model selection;
- baselines include depth-only, local-error-only, topology-only, and combined
  predictors where the scientific question requires them;
- metrics include exactness, node accuracy, timing/depth error, and predecessor
  validity;
- report per-family and per-depth results, not only pooled means;
- report uncertainty and sample sizes;
- distinguish interpolation, size extrapolation, topology shift, and depth
  extrapolation.

## Stop conditions

Stop if:

- a test split influenced training or model selection;
- thresholds change after test outcomes;
- depth and topology are confounded but conclusions attribute causality;
- disconnected graphs are silently removed;
- an OOD claim rests on in-distribution performance;
- the analysis would require an unapproved model or compute budget.

## Outputs

A frozen evaluation protocol, manifest, per-instance predictions, metrics,
uncertainty, leakage audit, and a claims table that states what the design can
and cannot support.
