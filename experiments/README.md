# Experiments

## Phase 0 pilot

- build_phase0_dataset.py writes the frozen pilot to an empty output directory.
- run_phase0_smoke.py builds the pilot, applies the frozen gates, and writes
  metrics.json and run_manifest.json.

Run from the repository root:

    python experiments/run_phase0_smoke.py --output results/phase0/pilot

The output must not already exist. A nonzero exit means at least one gate
failed; preserve that artifact and investigate rather than overwriting it.

No model training or Phase 1 experiment belongs here yet.
