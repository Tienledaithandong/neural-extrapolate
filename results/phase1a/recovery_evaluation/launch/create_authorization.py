#!/usr/bin/env python
"""Create the evaluation-only authorization for the Phase 1A-R held-out split."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
PROTOCOL_SHA = 'ae33e35f986406478cc1614ca7f30e5fcb96aa0914d42119c3030ec4042eb9dc'
BASE_PROTOCOL_SHA = '4f0c7e040c04797633cb6b1f0cea92e0083152bcae4330d1cf4e59a9b7d17b09'
D1_CONTENT = 'eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c'
CHECKPOINTS = {
    42: {'experiment': 'R001', 'sha256': '12d57434f2cc5d7adb76337899129c67d29c310ed6ee127c6eaf6e18f9bf0fc6'},
    43: {'experiment': 'R002', 'sha256': '72aed54f95ff92f65b72a254551681fc4c9f3599f5a53947858210d13f207fc5'},
    44: {'experiment': 'R003', 'sha256': 'e4e80da1308ea4988281d00b0413a38071b565f5eddb048f47e0b2df6b4d1128'},
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def main() -> int:
    preflight = json.loads((ROOT / 'results/phase1a/recovery_evaluation/preflight.json').read_text(encoding='utf-8'))
    if preflight['status'] != 'PASS_READY_FOR_HELDOUT_AUTHORIZATION':
        raise RuntimeError('preflight has not passed')
    protocol_path = ROOT / 'configs/phase1a/proposed_protocol_v0.5.0.json'
    if sha256(protocol_path) != PROTOCOL_SHA:
        raise RuntimeError('protocol hash mismatch')
    d1_manifest_path = ROOT / 'data/phase1a/v0.4.1-d1/manifest.json'
    d1_manifest = json.loads(d1_manifest_path.read_text(encoding='utf-8'))
    if d1_manifest['content_sha256'] != D1_CONTENT:
        raise RuntimeError('D1 content mismatch')
    inputs_path = ROOT / 'data/phase1a/v0.4.1-d1/inputs.npz'
    with np.load(inputs_path, allow_pickle=False) as archive:
        splits = archive['split']
        ids = archive['graph_id']
        indices = np.flatnonzero(splits == 'validation_iid')
        ordered_ids = [str(ids[index]) for index in indices]
    if len(ordered_ids) != 120 or len(set(ordered_ids)) != 120:
        raise RuntimeError('held-out split is not exactly 120 unique graphs')
    ids_hash = sha256_bytes(('\n'.join(ordered_ids) + '\n').encode('utf-8'))
    if ids_hash != preflight['runtime_split']['ordered_graph_ids_sha256']:
        raise RuntimeError('held-out ordered identity differs from preflight')
    authorization = {
        'approval_granted_at_utc': '2026-12-01T06:33:43Z',
        'approved_checkpoints': [
            {'checkpoint_step': 2500, 'experiment': item['experiment'], 'seed': seed, 'sha256': item['sha256']}
            for seed, item in CHECKPOINTS.items()
        ],
        'approved_seeds': [42, 43, 44],
        'approved_splits': ['validation_iid'],
        'approved_stages': ['evaluation'],
        'authorization_id': 'phase1a-recovery-heldout-v0.5.0',
        'authorized_evaluation_runs': 3,
        'authorized_runs': 0,
        'candidate_status': 'APPROVED_FOR_EXECUTION',
        'checkpoint_policy': 'final_fixed_budget',
        'checkpoint_sha256_by_seed': {str(seed): item['sha256'] for seed, item in CHECKPOINTS.items()},
        'cpu_math_threads': 8,
        'dataset_access': True,
        'dataset_content_sha256': D1_CONTENT,
        'dataset_generation_protocol_sha256': BASE_PROTOCOL_SHA,
        'dataset_inputs_sha256': 'b77c60be3cb59f70cbf2d7ba0868e80d8306fb2058f78c298ec307975eb232e6',
        'dataset_manifest_file_sha256': 'e3d68e69f78bca97891883477e459d10d42d89988b89f7f0c22a2004b1ebaf84',
        'dataset_targets_sha256': '3f7651655e8a02bbea54dceb8ba25ff9654aef26d69d4c463ca4e3e17e107dcb',
        'd2_d3_generation': False,
        'device': 'cpu',
        'diagnostic_evaluation': False,
        'evaluation': True,
        'evaluation_authorized': True,
        'evaluation_scope': 'CPU FP32 neural inference only; the three frozen step-2500 recovery checkpoints on the 120 accepted validation_iid graphs; no optimizer, no held-out used for selection, no diagnostic, no OOD.',
        'execution_approval_recorded': True,
        'gpu_authorized': False,
        'heldout_split': {
            'count': 120,
            'name': 'validation_iid',
            'ordered_graph_ids_sha256': ids_hash,
            'ordered_graph_ids': ordered_ids,
            'role': 'optimization',
        },
        'human_approval_reference': 'Phase 1A-R Independent Held-Out Evaluation Authorization, 2026-12-01',
        'human_approved': True,
        'implementation_commit': '7d26c19aef4c7ecb3e854595a71764cca89bbf51',
        'max_checkpoint_graph_evaluations': 360,
        'max_optimizer_steps': 0,
        'metric_definitions_sha256': '50aa786f6da64de26a28de332841fa0bd356c377bfa70d629dd01860f15853cb',
        'ood_evaluation': False,
        'ood_generation': False,
        'per_seed': True,
        'precision': 'FP32',
        'predictor_fitting': False,
        'protocol_sha256': PROTOCOL_SHA,
        'protocol_version': '0.5.0',
        'required_completion_steps': 2500,
        'seed_selection': False,
        'source_commit': '7d26c19aef4c7ecb3e854595a71764cca89bbf51',
        'stages': ['evaluation'],
        'training': False,
        'training_authorized': False,
        'validation_used_for_checkpoint_selection': False,
    }
    output = ROOT / 'authorization/phase1a_recovery_heldout_v0.5.0.json'
    if output.exists():
        raise FileExistsError(output)
    output.write_bytes((json.dumps(authorization, indent=2, sort_keys=True) + '\n').encode('utf-8'))
    print(json.dumps({'authorization': str(output), 'sha256': sha256(output), 'graphs': len(ordered_ids), 'ordered_graph_ids_sha256': ids_hash}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())