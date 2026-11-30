# Configurations

phase0_protocol.json is the frozen Phase 0 protocol, version 1.0.0, SHA-256
049450cf47b6846ad6f76a5cc4a20ffe1dc40e62f19e904c7113ac20d3c63569.

The smoke runner pins that hash and refuses to execute if the file changes.
Do not edit a frozen protocol after observing results. A correction requires a
versioned amendment, human approval, and a full rerun.

phase1a/proposed_protocol.json is the proposed Phase 1A protocol, version
0.1.0, SHA-256
`2761d59dc070d755aed19113a3bcdeb709308eda14b5af041bfb8d8a597df80a`.
It is **not frozen and not authorized**. Its presence is a planning artifact;
it does not permit dataset generation, model implementation, training, GPU
experiments, or OOD evaluation.
