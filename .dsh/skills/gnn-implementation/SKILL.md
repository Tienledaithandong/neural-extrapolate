---
name: gnn-implementation
description: >-
  Dormant until Phase 1 is explicitly authorized. Governs future sparse,
  parameter-bounded graph neural reasoners: fewer than one million trainable
  parameters, no pretrained language models or external inference APIs, no
  premature novel architecture, and profiling within 8 GB VRAM.
metadata:
  author: NeuralExtrapolate
  version: "0.1.0"
  scope: project
user-invocable: true
---

# GNN Implementation

## Authorization gate

This skill is dormant. Do not write or train a neural model while the project
is in Phase 0. Activation requires:

1. a reviewed Phase 0 GO decision;
2. written Phase 1 authorization from the human researcher;
3. a frozen model comparison and evaluation protocol.

Repository presence alone is not authorization.

## Non-negotiable constraints

- Fewer than 1,000,000 trainable parameters, counted over every trainable
  tensor, including readout and normalization parameters.
- Sparse graph representation. No dense n-by-n adjacency except a tested tiny
  fixture.
- No pretrained language model, foundation model, or external inference API.
- No new architecture proposed before a published baseline is reproduced.
- No neural training on CPU during Phase 0. Future training must fit the
  8,188 MiB RTX 4060 Laptop GPU.
- Every model change needs a parameter budget and a profile, not an estimate
  presented as a measurement.

## Procedure

1. State the scientific question and the baseline being reproduced.
2. Write a parameter budget table: module, shape, trainable count, total.
3. Implement the smallest sparse baseline that answers the question.
4. Add shape, permutation, and parameter-count tests before training.
5. Fix seeds and record dataset, manifest, commit, and environment.
6. Profile one forward/backward step and peak VRAM before any long run.
7. Stop if the parameter or VRAM limit is exceeded; do not silently shrink the
   model or dataset to fit.
8. Report measured evidence separately from architectural speculation.

## Stop conditions

Stop if:

- Phase 0 is still active;
- the parameter count is unknown or at least 1,000,000;
- a pretrained model or external API is required;
- the architecture is novel but the baseline has not been reproduced;
- the run would exceed 8 GB VRAM or the approved budget;
- an OOD test split would be used for model selection.
