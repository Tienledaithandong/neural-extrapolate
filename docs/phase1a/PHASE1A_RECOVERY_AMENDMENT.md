# Phase 1A-R — fixed-budget recovery amendment

Status: **candidate, pending explicit human approval of the v0.5.0 protocol hash and the new compute budget**. No recovery training has run.

## 1. Original campaign closure

The original v0.4.1 main-training campaign is closed **INCOMPLETE**. Its evidence is preserved without rerun, resume, overwrite, or retroactive acceptance.

| Experiment | Seed | Execution | Confirmed optimizer steps | Preserved checkpoint |
|---|---:|---|---:|---|
| E001 | 42 | PASS (D0 tiny) | 500 | `ba0c1bf3...` |
| E002 | 43 | PASS (D0 tiny) | 500 | `2b469c2f...` |
| E003 | 44 | PASS (D0 tiny) | 500 | `40e9c3af...` |
| E004 | 42 | INCOMPLETE — external harness interruption | 2,500 (range 2,500–3,000) | `0d8e7380...` |
| E005 | 43 | INCOMPLETE — registered 1,800 s wall limit | 8,500 (range 8,500–9,000) | `94b88b23...` |
| E006 | 44 | NOT RUN | 0 | none |

Historical confirmed optimizer steps: **12,500**. Historical supported upper bound: **13,500**. Historical training launches: **5**. The saved E004/E005 checkpoints remain descriptive development evidence; neither run is reclassified as normally complete.

E006's original authorization is preserved byte-for-byte. Because the repository has no authorization-revocation mechanism, closure is recorded in the sidecar `authorization/phase1a_training_v0.4.1_e006.closure.json`; the original file is neither deleted nor rewritten. E006 is not to be launched under the original campaign.

G5 remains **PASS** 3/3 seeds (12/12 D0 graphs each). D0 and D1 remain accepted (372 formal graphs). Original **G6 and G7 remain UNEVALUATED** and are NO-GO for formal held-out evaluation pending a new, separately authorized campaign.

Frozen historical anchors:

- source commit `cd7d9b1d16710403c2e14f16cc3486ef8c980d9d`;
- review evidence `results/phase1a/main-training-review/evidence.json`, SHA-256 `db17a14b91a63c482c262e277339a68f6be4ce0df8135e7fe54e3cee1b755caa`;
- protocol v0.4.1 SHA-256 `4f0c7e040c04797633cb6b1f0cea92e0083152bcae4330d1cf4e59a9b7d17b09`;
- D1 parent content `eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c`;
- D1 parent manifest `e3d68e69f78bca97891883477e459d10d42d89988b89f7f0c22a2004b1ebaf84`;
- isolated view content `654f84b37f625767a060b5c479ba486a535d11c2b6b52a24d973c788b209953c`;
- isolated view manifest `3724c4826b33d1f2595fb812991f389d2bb984cd852729b14e8084f3215c83fa`.

## 2. Design provenance and fixed budget

This recovery design is **not preregistered**. It was selected after observing the preserved E004/E005 internal-tune development curves. Both runs reached internal-tune graph-exact first reach 1.0 and raw balanced visited accuracy 1.0 by step 500; E004 preserved a step-2,500 checkpoint. A budget of 2,500 steps therefore retains five registered evaluation points and the observed development horizon without extending the failed original 20,000-step schedule.

The recovery protocol fixes the primary checkpoint **before any new training**: `checkpoint.pt` at exactly step 2,500. Internal-tune ranking is logged descriptively only. An earlier checkpoint is never substituted, including if it ranks better.

## 3. Protocol v0.5.0 changes

File: `configs/phase1a/proposed_protocol_v0.5.0.json`; SHA-256 `ae33e35f986406478cc1614ca7f30e5fcb96aa0914d42119c3030ec4042eb9dc`.

Only these protocol changes are made:

- campaign `phase1a-r`; version `0.5.0`; three seeds 42/43/44; exactly three runs;
- `main_steps = required_completion_steps = 2,500`; evaluation at 500/1000/1500/2000/2500;
- `fixed_budget = true`; no patience-based early stopping;
- `checkpoint_policy = final_fixed_budget`; final step-2,500 checkpoint is primary;
- CPU, FP32, exactly eight CPU math threads; 1,800 s per run; 5,400 s combined;
- 7,500 new optimizer steps; 100 MB new-checkpoint storage ceiling;
- dataset generation protocol hash preserved separately as `4f0c...`; training protocol hash is v0.5.0;
- G6/G7 definitions and thresholds are unchanged, but now apply prospectively to the three recovery seeds;
- original G6/G7 remain explicitly UNEVALUATED.

Unchanged: architecture (42,498 trainable parameters), losses and weights, AdamW learning rate/weight decay, batching, training state feedback, autonomous horizon (up to 32 rounds, truncated at `n_g`), raw and corrected prediction definitions, graph allocations, IID isolation, reserved OOD closure.

## 4. Data and authorization binding

Training may open only `data/phase1a/v0.4.1-d1-train-view`. The v0.5.0 loader binds:

- training protocol SHA-256 = v0.5.0;
- dataset generation protocol SHA-256 = historical `4f0c...`;
- parent D1 content and manifest hashes above;
- training-view content and manifest hashes above.

Implementation commit: `331e87b81377d873f21a5e93b3b91f7f67115072`. Candidate templates are `authorization/phase1a_recovery_r001.candidate.json`, `...r002...`, and `...r003...`; all approval flags are false, so they are not executable authorizations. Each independently approved run must be reissued at its final path.

Each recovery run requires its own authorization file. The authorization must set: `protocol_sha256` = v0.5.0 hash; `dataset_generation_protocol_sha256` = `4f0c...`; the four dataset/view hashes; `human_approved=true`; `execution_approval_recorded=true`; `training=true`; `dataset_access=true`; one approved seed; `authorized_runs=1`; `approved_stages=["main"]`; `max_optimizer_steps=2500`; `cpu_math_threads=8`; `device="cpu"`; `precision="FP32"`; `max_training_command_seconds=1800`; `gpu_authorized=false`; `ood_generation=false`; `ood_evaluation=false`; and the recovery source commit.

## 5. Resource budget

The recovery campaign requests **separate** approval for:

| Item | Request |
|---|---:|
| New training launches | 3 |
| New optimizer steps | 7,500 |
| Maximum combined training-command runtime | 5,400 s |
| Per-run wall limit | 1,800 s |
| New checkpoint storage ceiling | 100 MB |

The 100 MB ceiling covers the aggregate final checkpoints for R001–R003 only. Historical checkpoints are preserved outside this new ceiling; their aggregate is 2,646,857 bytes. These runs are a new Phase 1A-R budget and do **not** consume or reinterpret the original six-run budget. If all three complete, cumulative confirmed optimizer steps will be **20,000** (supported upper bound 21,000).

## 6. Held-out evaluation rules (prospective)

Formal neural held-out evaluation remains unauthorized until all three step-2,500 checkpoints are completed, frozen, and separately reviewed.

- Split: all 120 frozen `validation_iid` graphs; no diagnostic or OOD graphs.
- G6: raw thresholded visited state under oracle-conditioned inputs; one balanced accuracy over all eligible node-rounds across the 120 graphs; both visited classes must be present; threshold **≥ 0.98**.
- G7: monotonicity-corrected autonomous visited state; first reach truncated at `n_g`; graph-exact count divided by 120; threshold **≥ 0.90**.
- Each seed is evaluated independently. No seed selection and no checkpoint selection using validation targets.
- These are recovery criteria only. They do not establish a PASS for original v0.4.1.

## 7. Execution contract

Runs execute sequentially, each from fresh initialization, with separate output directories and independent authorizations. A successful run must complete exactly 2,500 optimizer steps, preserve the five registered evaluation points, save the step-2,500 checkpoint, write a `completed` run manifest, and exit 0. A wall-time termination, external interruption, or incomplete step count is **INCOMPLETE**, not success. No automatic retry.

Use the verified native Windows Task Scheduler + deadline supervisor pattern; no new scheduler or job-management framework. The supervisor deadline is 1,800 s and must return a failing status on timeout. Set `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, `CUDA_VISIBLE_DEVICES=-1`; the runner verifies effective PyTorch intra-op and inter-op threads are 8 before training.

Exact training commands (to be run after approval; paths relative to the repository root):

```powershell
$env:OMP_NUM_THREADS='8'; $env:MKL_NUM_THREADS='8'; $env:CUDA_VISIBLE_DEVICES='-1'
python -c "import subprocess, sys; sys.exit(subprocess.run([sys.executable, *sys.argv[1:]], timeout=1800).returncode)" experiments/phase1a/run_training.py --config configs/phase1a/proposed_protocol_v0.5.0.json --stage main --seed 42 --device cpu --dataset data/phase1a/v0.4.1-d1-train-view --output results/phase1a/recovery-r001 --authorization authorization/phase1a_recovery_r001.json
```

Repeat with seed 43/output `recovery-r002`/authorization `r002`, then seed 44/output `recovery-r003`/authorization `r003`. Each command must be launched through the native scheduler with a 1,800 s deadline; do not run them in parallel.

## 8. Verification and approval blockers

Quality checks and historical hash verification are recorded in `results/phase1a/recovery_preparation/`. Required before launch: v0.5.0 hash approval, explicit 7,500-step/5,400-second budget approval, source-commit binding, three independent authorizations, and a fresh execution preflight recording thread settings.

Remaining blockers: the v0.5.0 protocol is not approved; no recovery authorization exists; formal held-out evaluation, D2/D3, GPU, and OOD remain unauthorized.