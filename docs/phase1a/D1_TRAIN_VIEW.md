# D1 training-view isolation

**Status:** verified implementation correction; E004 remains blocked pending
human authorization. No E004 authorization or run exists.

## Root cause and correction

The generic `Phase1ADataset.load` materializes both D1 archives before any
role selection. That path therefore reads all 120 IID target rows even when a
caller only intends to use the 240 training graphs. Main training now requires
the derived `data/phase1a/v0.4.1-d1-train-view`, whose manifest identifies it
as `phase1a_train_view` and whose loader validates authorization, view
identity, and input roles before opening the view target archive. Pointing main
training at canonical D1 fails closed before its target archive is opened.

The view is a projection, not a new dataset. It copies 240 accepted train rows
(192 optimization, 48 internal_tune) and generates zero new graph instances. It
contains no IID, diagnostic, or OOD graph identity or target row.

## Projection and hashes

The extractor verifies the accepted parent D1 content and manifest hashes,
selects exactly the train rows, rebases node and arc pointers locally, preserves
the parent padding, dtypes, masks, and all seven target arrays, and verifies the
accepted train-pool content hash `b41651195e014a689d0dfb58e0b6ba895a673a01dd515a3defd8529356512653`.
Only then does it remove `target_depth`, which the D1 acceptance note records
as audit-only and which the model batch extractor does not consume. The retained
`targets["depth"]` array is a BFS target array, not the audit-only input.

The removed field changes the written view's content hash. The view records both
definitions explicitly:

- `parent.train_content_sha256` = accepted pre-removal train-pool hash `b416...`.
- `content_sha256` = written view hash `654f84b37f625767a060b5c479ba486a535d11c2b6b52a24d973c788b209953c`.

Current artifacts:

| Artifact | SHA-256 |
|---|---|
| view manifest | `3724c4826b33d1f2595fb812991f389d2bb984cd852729b14e8084f3215c83fa` |
| view inputs | `687b24b560a0e844bd854baea434cfd52e77113dd1146a5436d20b5a336e4fe9` |
| view targets | `f4cb8090a64b197a7df5def433574816b34e8ae3e484707f5a1f268646698521` |

A second independent extraction was byte-identical for all three files.

## Required authorization binding

Main training authorization must retain the existing meaning of
`dataset_manifest_sha256` (the accepted parent D1 **content** hash) and add:

| Field | Required value |
|---|---|
| `dataset_manifest_sha256` | `eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c` |
| `dataset_manifest_file_sha256` | `e3d68e69f78bca97891883477e459d10d42d89988b89f7f0c22a2004b1ebaf84` |
| `training_view_content_sha256` | `654f84b37f625767a060b5c479ba486a535d11c2b6b52a24d973c788b209953c` |
| `training_view_manifest_sha256` | `3724c4826b33d1f2595fb812991f389d2bb984cd852729b14e8084f3215c83fa` |

The view manifest itself records the parent artifact hashes and the accepted
`parent.train_content_sha256`. The loader verifies all four bindings before
opening the view target archive.

## Prospective E004 command

```powershell
python -c "import subprocess, sys; sys.exit(subprocess.run([sys.executable, *sys.argv[1:]], timeout=1800).returncode)" experiments/phase1a/run_training.py --config configs/phase1a/proposed_protocol_v0.4.1.json --stage main --seed 42 --device cpu --dataset data/phase1a/v0.4.1-d1-train-view --output results/phase1a/main-seed42 --authorization authorization/phase1a_training_v0.4.1_e004.json
```

Creating that authorization, and running E004, require separate human approval.
