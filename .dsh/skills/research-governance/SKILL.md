---
name: research-governance
description: >-
  Use before any NeuralExtrapolate phase, scientific gate, protocol change,
  result claim, or deviation. Enforces pre-registration, human authorization,
  separation of exploratory and confirmatory work, and preservation of negative
  results.
metadata:
  author: NeuralExtrapolate
  version: "0.1.0"
  scope: project
user-invocable: true
---

# Research Governance

## When to use

Use this skill when a task:

- starts or ends a research phase;
- defines, freezes, evaluates, or changes a scientific gate;
- changes a protocol, endpoint, metric, split, seed, or exclusion rule;
- interprets a result or drafts a claim;
- must decide whether Phase 1 may begin.

Do not use it to justify skipping review. It exists to slow down unjustified
claims, not to speed up execution.

## Required inputs

- The current phase and written human authorization.
- The frozen protocol or gate configuration, with version and hash.
- The proposed action and the evidence it would produce.
- Whether the work is exploratory or confirmatory.

## Procedure

1. Read AGENTS.md and docs/RESEARCH_GOVERNANCE.md.
2. Confirm the action is inside the authorized phase. The current checkpoint
   authorizes environment review only. Phase 0, once explicitly authorized,
   covers CPU reference work and smoke validation; it never authorizes training.
3. Confirm the protocol, gate thresholds, splits, metrics, and seeds were frozen
   before the relevant outcomes were observed.
4. If this is a new analysis, label it exploratory or confirmatory and keep the
   artifacts separate.
5. If a deviation is needed, stop, record it in docs/RESEARCH_DECISIONS.md, and
   request human approval. Do not edit a frozen file in place.
6. Check that negative results, failed runs, and old manifests are preserved.
7. State the decision, evidence, uncertainty, and remaining human decision.

## Outputs

A governance note containing:

- phase and authorization status;
- protocol/gate version and hash;
- exploratory or confirmatory status;
- pass/fail/blocked decision with metric evidence;
- deviations and corrections;
- explicit statement of what the agent may not decide.

## Stop conditions

Stop if any of the following is true:

- no documented human authorization for the phase;
- the protocol or gate was changed after outcomes were seen;
- the work would tune on held-out OOD/test data;
- the work would train a model in Phase 0;
- a validation check would be removed to obtain a pass;
- the result would be stated more strongly than the evidence permits.

The agent may recommend GO or NO-GO. Only the human researcher decides.
