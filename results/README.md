# Results

## Phase 0 pilot

results/phase0/pilot is the immutable Phase 0 artifact:

- inputs.npz - graph structure and source only;
- targets.npz - exact BFS and Bellman-Ford targets;
- manifest.json - generation records, key lists, audits, and reserved splits;
- metrics.json - all seven frozen gates and measured counters;
- run_manifest.json - environment, command, source commit, and hashes.

Decision: GO, infrastructure only. See docs/PHASE0_RESULTS.md for the
interpretation and docs/LIMITATIONS.md for what it does not establish.

Do not overwrite this directory. A rerun writes to a new path and preserves the
old artifact, including failures. A nonzero smoke exit is a result, not a file
to delete.

No neural model, training run, validation run, or OOD-test evaluation exists.
