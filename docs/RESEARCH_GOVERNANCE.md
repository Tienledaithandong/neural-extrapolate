# Research Governance

Status: active repository policy. This document operationalises the
non-negotiable rules in AGENTS.md; it does not replace human authorization.

## 1. Roles and authority

- **Human researcher / principal investigator** authorizes phases, gate
  decisions, protocol changes, remote pushes, package installation, and any use
  of additional compute.
- **Research agent** prepares protocols, implements references, runs authorized
  checks, records evidence, and surfaces uncertainty. The agent may not approve
  its own gate or promote a hypothesis to a finding.

## 2. Phase 0 gate lifecycle

1. **Pre-register.** Freeze the hypothesis, endpoints, splits, metrics, seeds,
   exclusion rules, and pass/fail gates before running confirmatory checks.
   Record a content hash of the gate configuration and protocol.
2. **Review.** Human researcher confirms the protocol is scientifically
   appropriate and authorizes execution.
3. **Execute.** Run exactly the frozen protocol on the frozen environment.
   Preserve raw logs, manifests, environment records, and failures.
4. **Evaluate.** Apply the gates mechanically. Do not move thresholds after
   seeing outcomes.
5. **Report.** Separate measured evidence, interpretation, limitations, and
   recommendation. A GO recommendation is not authorization to start Phase 1.
6. **Decide.** Human researcher records GO, NO-GO, or conditional GO and the
   required follow-up.

No Phase 1 work starts from an agent-only decision.

## 3. Frozen protocols and amendments

A protocol is frozen when its configuration file, code revision, and gate
criteria are committed and hashed. After confirmatory results are observed:

- Do not edit the frozen files in place.
- Create a versioned amendment that states what was wrong, why the change is
  necessary, what result motivated it, and which analyses will be rerun.
- Preserve the original files and results.
- Obtain human approval before rerunning.
- Report both versions, including any change in conclusion.

Exploratory analysis is allowed only on training/validation data and must be
labelled exploratory. It may generate a new hypothesis, not confirm one.

## 4. Evidence and reporting standards

Every result record must include:

- Git commit and working-tree status.
- Protocol and gate configuration hashes.
- Dataset manifest and file hashes.
- Split seeds and generation seeds.
- Actual dependency and interpreter versions.
- Hardware/CPU/GPU mode.
- Exact command and exit status.
- Raw metrics and failure logs.
- Whether the run was exploratory or confirmatory.

Report point estimates with uncertainty where applicable. Report negative and
null results. Do not describe a plan as a completed experiment. Do not call an
implementation correct merely because it runs.

## 5. Data governance

- Split seeds and instance seeds are disjoint and recorded.
- Disconnected graphs are retained unless the frozen protocol explicitly
  defines a labelled exclusion; exclusion counts must be reported.
- Exact duplicate graphs are detected. Structural isomorphism is a separate
  leakage risk and must be reported, not silently assumed absent.
- Algorithm targets live separately from model inputs. Audit metadata may
  contain target summaries but must not be fed to models.
- Held-out OOD/test splits are not inspected or tuned against until the
  confirmatory evaluation is frozen and authorized.
- Raw data and manifests are immutable. Derived files name their source hash.

## 6. Literature and mathematical integrity

- Access every source or mark it unverified.
- Never infer a paper's theorem, experiment, or limitation from its title.
- Distinguish established results, author claims, our hypotheses, assumptions,
  and gaps.
- Mathematical statements need definitions, assumptions, and a checked proof
  or an explicit citation. Conjectures are labelled conjectures.
- Novelty claims require a documented search and human review.

## 7. Environment and security

- The environment is inspected before use; versions are recorded.
- Third-party skills, plugins, and scripts are untrusted until reviewed.
  Installation or execution requires human authorization.
- No external inference APIs, telemetry, or credentials in experiment code.
- No remote pushes without explicit authorization.
- Resource limits are fail-closed: stop on violation, do not downsample silently.

## 8. Incident and deviation log

Record deviations from the protocol in docs/RESEARCH_DECISIONS.md with:

- timestamp, operator, affected run, what happened, why, evidence, impact,
  corrective action, and whether rerun is required.

Never delete an incident because the final result looks better.

## 9. Review checklist

- [ ] Human authorization recorded.
- [ ] Protocol and gates frozen and hashed before execution.
- [ ] Environment and dependency versions recorded.
- [ ] CPU-only and no-training constraints verified.
- [ ] Split seeds disjoint; duplicates and isomorphism risk audited.
- [ ] Test/OOD data untouched.
- [ ] Reference algorithms cross-validated independently.
- [ ] Failures and negative results preserved.
- [ ] Report separates evidence from interpretation.
- [ ] Phase 1 remains blocked pending a human decision.
