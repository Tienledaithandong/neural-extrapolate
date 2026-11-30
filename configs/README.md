# Configurations

phase0_protocol.json is the frozen Phase 0 protocol, version 1.0.0, SHA-256
049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569.

The smoke runner pins that hash and refuses to execute if the file changes.
Do not edit a frozen protocol after observing results. A correction requires a
versioned amendment, human approval, and a full rerun.

phase1a/proposed_protocol.json is the v0.2.0 Phase 1A protocol that
produced the preserved NO-GO capacity report. Its SHA-256 is
`c75b5b68a4a7e990ab56c71f6f1db803ab034ff08fb133dba4c12823b3a2c1c2`.
The same value is recorded in `docs/phase1a/PREREGISTRATION.md`. It is
historical evidence and is **not authorized for execution**.

phase1a/proposed_protocol_v0.3.0.json is the PA-002 draft, version 0.3.0,
SHA-256
`dd139c6d05d485db8c981d855f7dff52947310087d7214df055943122317d714`.
See `docs/phase1a/PA002_CAPACITY_AMENDMENT.md`. It is **not frozen and not
authorized for execution**. Its presence does not permit formal dataset
generation, training, GPU experiments, predictor fitting, or OOD evaluation.
