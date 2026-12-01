#!/usr/bin/env python
"""Preflight for the Phase 1A-R independent held-out evaluation."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'src'))

from models.bfs_mpnn_gru import BFSMPNNGru, count_trainable_parameters

PROTOCOL_SHA = 'ae33e35f986406478cc1614ca7f30e5fcb96aa0914d42119c3030ec4042eb9dc'
SOURCE_HEAD = '7d26c19aef4c7ecb3e854595a71764cca89bbf51'
BASE_PROTOCOL_SHA = '4f0c7e040c04797633cb6b1f0cea92e0083152bcae4330d1cf4e59a9b7d17b09'
D1_CONTENT = 'eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c'
D1_MANIFEST = 'e3d68e69f78bca97891883477e459d10d42d89988b89f7f0c22a2004b1ebaf84'
VIEW_CONTENT = '654f84b37f625767a060b5c479ba486a535d11c2b6b52a24d973c788b209953c'
VIEW_MANIFEST = '3724c4826b33d1f2595fb812991f389d2bb984cd852729b14e8084f3215c83fa'
CHECKPOINTS = {
    42: {'experiment': 'R001', 'sha256': '12d57434f2cc5d7adb76337899129c67d29c310ed6ee127c6eaf6e18f9bf0fc6'},
    43: {'experiment': 'R002', 'sha256': '72aed54f95ff92f65b72a254551681fc4c9f3599f5a53947858210d13f207fc5'},
    44: {'experiment': 'R003', 'sha256': 'e4e80da1308ea4988281d00b0413a38071b565f5eddb048f47e0b2df6b4d1128'},
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def git(*args: str) -> str:
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def expected_file(path: Path, expected: str) -> str:
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(f'hash mismatch: {path}: {actual} != {expected}')
    return actual


def main() -> int:
    checks: dict[str, Any] = {}
    head = git('rev-parse', 'HEAD')
    if head != SOURCE_HEAD:
        raise RuntimeError(f'approved source HEAD mismatch: {head}')
    checks['git_head'] = head
    status = git('status', '--porcelain')
    status_lines = [line for line in status.splitlines() if line.strip()]
    own_prefix = 'results/phase1a/recovery_evaluation/'
    unrelated = [line for line in status_lines if own_prefix not in line]
    if unrelated:
        raise RuntimeError(f'worktree is not clean at preflight: {unrelated}')
    checks['initial_worktree_clean'] = True
    checks['preflight_own_untracked_artifacts_ignored'] = [line for line in status_lines if own_prefix in line]

    artifacts = {
        'protocol': ('configs/phase1a/proposed_protocol_v0.5.0.json', PROTOCOL_SHA),
        'd0_inputs': ('data/phase1a/v0.4.1-d0/inputs.npz', '53a0c06848d73ed55571c153de89c266fe8ca62863d1652f19a84b23805a9c64'),
        'd0_targets': ('data/phase1a/v0.4.1-d0/targets.npz', '3d48b62e15ef763c9538db79d0e4bb2297bd595305c25cfd0da06648321bb24f'),
        'd0_manifest': ('data/phase1a/v0.4.1-d0/manifest.json', 'b111a8ccd93c8685d0e8f835032cc975c17e020f2f08852e17d7c89c5bbf3c8e'),
        'd1_inputs': ('data/phase1a/v0.4.1-d1/inputs.npz', 'b77c60be3cb59f70cbf2d7ba0868e80d8306fb2058f78c298ec307975eb232e6'),
        'd1_targets': ('data/phase1a/v0.4.1-d1/targets.npz', '3f7651655e8a02bbea54dceb8ba25ff9654aef26d69d4c463ca4e3e17e107dcb'),
        'd1_manifest': ('data/phase1a/v0.4.1-d1/manifest.json', D1_MANIFEST),
        'view_inputs': ('data/phase1a/v0.4.1-d1-train-view/inputs.npz', '687b24b560a0e844bd854baea434cfd52e77113dd1146a5436d20b5a336e4fe9'),
        'view_targets': ('data/phase1a/v0.4.1-d1-train-view/targets.npz', 'f4cb8090a64b197a7df5def433574816b34e8ae3e484707f5a1f268646698521'),
        'view_manifest': ('data/phase1a/v0.4.1-d1-train-view/manifest.json', VIEW_MANIFEST),
    }
    checks['artifacts'] = {name: expected_file(ROOT / path, expected) for name, (path, expected) in artifacts.items()}

    protocol = load_json(ROOT / 'configs/phase1a/proposed_protocol_v0.5.0.json')
    d0 = load_json(ROOT / 'data/phase1a/v0.4.1-d0/manifest.json')
    d1 = load_json(ROOT / 'data/phase1a/v0.4.1-d1/manifest.json')
    view = load_json(ROOT / 'data/phase1a/v0.4.1-d1-train-view/manifest.json')
    if d0['content_sha256'] != 'b40fcab1ce27c1f0124b17896ef12c1234eb8418f0f7f88b76f107f268c08c2d':
        raise RuntimeError('accepted D0 content hash mismatch')
    if d1['content_sha256'] != D1_CONTENT or view['parent']['content_sha256'] != D1_CONTENT:
        raise RuntimeError('accepted D1 content identity mismatch')
    if d1['protocol_sha256'] != BASE_PROTOCOL_SHA or view['protocol_sha256'] != BASE_PROTOCOL_SHA:
        raise RuntimeError('dataset generation protocol identity mismatch')
    if d1['counts']['splits'] != {'train': 240, 'validation_iid': 120}:
        raise RuntimeError('D1 split counts changed')
    if d1['counts']['roles'] != {'internal_tune': 48, 'optimization': 312}:
        raise RuntimeError('D1 role counts changed')
    if 'development_diagnostic' in d1['counts']['unreachable_graphs'] and d1['counts']['unreachable_graphs']['development_diagnostic'] != 0:
        raise RuntimeError('development diagnostic graphs unexpectedly present in accepted D1')
    if d1['counts']['unreachable_graphs']['validation_iid'] != 35:
        raise RuntimeError('validation unreachable count changed')
    checks['d0_identity'] = {'graphs': d0['counts']['graphs'], 'content_sha256': d0['content_sha256']}
    checks['d1_identity'] = {'graphs': 360, 'train': 240, 'validation_iid': 120, 'roles': d1['counts']['roles'], 'content_sha256': D1_CONTENT}

    d1_instances = d1['instances']
    d1_train = [item for item in d1_instances if item['split'] == 'train']
    d1_val = [item for item in d1_instances if item['split'] == 'validation_iid']
    if len(d1_train) != 240 or len(d1_val) != 120:
        raise RuntimeError('D1 instance split membership mismatch')
    if {item['split'] for item in d1_instances} != {'train', 'validation_iid'}:
        raise RuntimeError('unexpected D1 split present')
    if any(item.get('role') not in {'optimization', 'internal_tune'} for item in d1_instances):
        raise RuntimeError('unexpected D1 role present')
    val_ids = [item['graph_id'] for item in d1_val]
    if len(set(val_ids)) != 120:
        raise RuntimeError('validation graph IDs are not unique')
    checks['validation_split'] = {
        'split': 'validation_iid',
        'ordered_graph_count': len(val_ids),
        'ordered_graph_ids_sha256': sha256_bytes(('\n'.join(val_ids) + '\n').encode('utf-8')),
        'unique_graph_ids': len(set(val_ids)),
        'families': {family: sum(item['family'] == family for item in d1_val) for family in sorted({item['family'] for item in d1_val})},
        'directed': sum(bool(item['directed']) for item in d1_val),
        'undirected': sum(not bool(item['directed']) for item in d1_val),
        'unreachable_graphs': d1['counts']['unreachable_graphs']['validation_iid'],
        'nodes_min': min(item['num_nodes'] for item in d1_val),
        'nodes_max': max(item['num_nodes'] for item in d1_val),
        'arcs_min': min(item['num_arcs'] for item in d1_val),
        'arcs_max': max(item['num_arcs'] for item in d1_val),
    }

    train_ids = {item['graph_id'] for item in d1_train}
    selected = view['selected_graphs']
    selected_ids = [item['graph_id'] for item in selected]
    if len(selected) != 240 or len(set(selected_ids)) != 240 or set(selected_ids) != train_ids:
        raise RuntimeError('training view does not exactly project the D1 train split')
    if view['role_counts'] != {'internal_tune': 48, 'optimization': 192}:
        raise RuntimeError('training view role counts changed')
    if view['content_sha256'] != VIEW_CONTENT:
        raise RuntimeError('training view content mismatch')
    checks['training_view'] = {
        'graphs': 240,
        'roles': view['role_counts'],
        'content_sha256': VIEW_CONTENT,
        'manifest_sha256': VIEW_MANIFEST,
        'exact_d1_train_projection': True,
        'contains_validation_graphs': bool(set(selected_ids) & set(val_ids)),
    }

    g5 = load_json(ROOT / 'results/phase1a/v0.4.1_g5/summary.json')
    if g5['g5'] != 'PASS' or g5['passed_seeds'] != 3 or [row['seed'] for row in g5['results']] != [42, 43, 44]:
        raise RuntimeError('G5 evidence is not the expected three-seed PASS')
    if any(row['autonomous_graphs_exact'] != 12 or row['graphs'] != 12 or row['decision'] != 'PASS' for row in g5['results']):
        raise RuntimeError('G5 per-seed exactness is not 12/12')
    checks['g5'] = {'decision': 'PASS', 'seeds': [42, 43, 44], 'per_seed_graphs_exact': '12/12', 'protocol_sha256': g5['protocol_sha256']}

    scheduler = load_json(ROOT / 'results/phase1a/recovery_preparation/scheduler_execution.json')
    scheduler_by_task = {item['task_name']: item for item in scheduler}
    checks['recovery_runs'] = {}
    for seed, expected in CHECKPOINTS.items():
        experiment = expected['experiment']
        run_dir = ROOT / f'results/phase1a/recovery-{experiment.lower()}'
        checkpoint_path = run_dir / 'checkpoint.pt'
        actual = expected_file(checkpoint_path, expected['sha256'])
        manifest = load_json(run_dir / 'run_manifest.json')
        selection = load_json(run_dir / 'checkpoint_selection.json')
        authorization = load_json(ROOT / f'authorization/phase1a_recovery_{experiment.lower()}.json')
        if manifest['status'] != 'completed' or int(manifest['steps']) != 2500 or int(manifest['checkpoint_step']) != 2500:
            raise RuntimeError(f'{experiment} manifest is not a completed 2500-step run')
        if manifest['seed'] != seed or manifest['protocol_sha256'] != PROTOCOL_SHA or manifest['dataset_manifest_sha256'] != D1_CONTENT:
            raise RuntimeError(f'{experiment} manifest identity mismatch')
        if manifest['parameter_count'] != 42498 or manifest['fixed_budget'] is not True or manifest['early_stopped'] is not False:
            raise RuntimeError(f'{experiment} completion contract mismatch')
        if manifest['evaluation_points'] != [500, 1000, 1500, 2000, 2500]:
            raise RuntimeError(f'{experiment} evaluation points changed')
        if selection['selected_checkpoint_step'] != 2500 or selection['selected_checkpoint'] != 'checkpoint.pt':
            raise RuntimeError(f'{experiment} checkpoint selection is not final fixed-budget')
        if selection['validation_targets_used'] is not False:
            raise RuntimeError(f'{experiment} used validation targets for selection')
        if authorization['seed'] != seed or authorization['training'] is not True or authorization['evaluation'] is not False:
            raise RuntimeError(f'{experiment} authorization scope mismatch')
        if authorization['protocol_sha256'] != PROTOCOL_SHA or authorization['dataset_manifest_sha256'] != D1_CONTENT:
            raise RuntimeError(f'{experiment} authorization identity mismatch')
        if authorization['source_commit'] != '74391667a752f08b8a54cc645f46f77d4db05009':
            raise RuntimeError(f'{experiment} authorization source commit changed')
        events = [json.loads(line) for line in (run_dir / 'events.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        if not events or int(events[-1].get('step', -1)) != 2500:
            raise RuntimeError(f'{experiment} event log does not end at step 2500')
        payload = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if payload['protocol_sha256'] != PROTOCOL_SHA or payload['dataset_manifest_sha256'] != D1_CONTENT:
            raise RuntimeError(f'{experiment} checkpoint identity mismatch')
        if payload['training_view_content_sha256'] != VIEW_CONTENT or payload['training_view_manifest_sha256'] != VIEW_MANIFEST:
            raise RuntimeError(f'{experiment} checkpoint view identity mismatch')
        if int(payload['seed']) != seed or int(payload['step']) != 2500 or payload['stage'] != 'main':
            raise RuntimeError(f'{experiment} checkpoint seed/step/stage mismatch')
        optimizer = payload['optimizer']
        state = optimizer['state']
        steps = sorted({int(value['step'].item()) for value in state.values() if 'step' in value})
        if len(state) != 16 or steps != [2500]:
            raise RuntimeError(f'{experiment} optimizer state is not 16 entries at step 2500')
        model = BFSMPNNGru()
        if count_trainable_parameters(model) != 42498:
            raise RuntimeError('runtime model parameter count changed')
        model.load_state_dict(payload['model'], strict=True)
        if any(not bool(torch.isfinite(value).all()) for value in payload['model'].values()):
            raise RuntimeError(f'{experiment} has non-finite parameters')
        if any(value.dtype != torch.float32 for value in payload['model'].values()):
            raise RuntimeError(f'{experiment} parameters are not FP32')
        command = load_json(ROOT / f'results/phase1a/recovery_preparation/launch/{experiment.lower()}/command_run.json')
        task_name = command.get('task_name') or f'NeuralExtrapolate-{experiment}-recovery-20261201'
        task = scheduler_by_task[task_name]
        if task['last_task_result'] != 0 or task['state'] != 'Ready' or task['trigger_count'] != 0 or task['action_count'] != 1:
            raise RuntimeError(f'{experiment} scheduler evidence is not the expected completed triggerless task')
        if int(command.get('command_wall_seconds', 0)) >= 1800:
            raise RuntimeError(f'{experiment} command exceeded the 1800 s supervisor deadline')
        stdout = (ROOT / f'results/phase1a/recovery_preparation/launch/{experiment.lower()}/stdout.log').read_text(encoding='utf-8')
        try:
            stdout_payload = json.loads(stdout)
        except json.JSONDecodeError as error:
            raise RuntimeError(f'{experiment} stdout is not the completed JSON record') from error
        if stdout_payload.get('steps') != 2500 or stdout_payload.get('checkpoint_step') != 2500:
            raise RuntimeError(f'{experiment} stdout lacks the completed 2500-step record')
        stderr = (ROOT / f'results/phase1a/recovery_preparation/launch/{experiment.lower()}/stderr.log').read_text(encoding='utf-8')
        if stderr.strip():
            raise RuntimeError(f'{experiment} stderr is non-empty')
        checks['recovery_runs'][str(seed)] = {
            'experiment': experiment,
            'checkpoint_sha256': actual,
            'checkpoint_step': 2500,
            'optimizer_state_entries': 16,
            'optimizer_step_values': [2500],
            'manifest_status': manifest['status'],
            'scheduler_last_task_result': task['last_task_result'],
            'scheduler_trigger_count': task['trigger_count'],
            'stdout_completed': True,
            'stderr_empty': True,
            'wrapper_exit_code': command.get('exit_code'),
            'wrapper_exit_code_null_annotated': command.get('wrapper_exit_code') is None and command.get('exit_code_source') == 'Task Scheduler LastTaskResult (wrapper ExitCode was null)',
        }

    historical = {
        'e004_evidence': 'results/phase1a/main-seed42/evidence.json',
        'e005_validation': 'results/phase1a/main-seed43/run_validation.json',
        'e006_closure': 'authorization/phase1a_training_v0.4.1_e006.closure.json',
    }
    historical_checks = {}
    for name, relative in historical.items():
        path = ROOT / relative
        if not path.exists():
            raise RuntimeError(f'historical evidence missing: {relative}')
        historical_checks[name] = {'path': relative, 'sha256': sha256(path)}
    e004 = load_json(ROOT / historical['e004_evidence'])
    e005 = load_json(ROOT / historical['e005_validation'])
    e006 = load_json(ROOT / historical['e006_closure'])
    if e004['execution_status'] != 'INCOMPLETE' or e005['execution_status'] != 'INCOMPLETE':
        raise RuntimeError('historical E004/E005 status was rewritten')
    if e006['status'] != 'closed_unused' or e006['runs_started'] != 0:
        raise RuntimeError('historical E006 closure changed')
    historical_checks['e004_status'] = e004['execution_status']
    historical_checks['e005_status'] = e005['execution_status']
    historical_checks['e006_status'] = e006['status']
    checks['historical_integrity'] = historical_checks

    ood_paths = sorted(str(path.relative_to(ROOT)) for path in (ROOT / 'data/phase1a').glob('*ood*'))
    if ood_paths:
        raise RuntimeError(f'OOD dataset artifacts unexpectedly present: {ood_paths}')
    if protocol['seeds']['ood_generated'] is not False:
        raise RuntimeError('protocol no longer records OOD as ungenerated')
    checks['iid_ood_isolation'] = {
        'd1_splits': d1['counts']['splits'],
        'development_diagnostic_present': 'development_diagnostic' in d1['counts']['splits'],
        'ood_directories_present': ood_paths,
        'ood_generated': protocol['seeds']['ood_generated'],
        'evaluation_role_isolation': 'validation_iid only',
    }

    database_inputs = np.load(ROOT / 'data/phase1a/v0.4.1-d1/inputs.npz', allow_pickle=False)
    split_values = database_inputs['split']
    role_values = database_inputs['role']
    id_values = database_inputs['graph_id']
    selected = np.flatnonzero(split_values == 'validation_iid')
    runtime_ids = [str(id_values[index]) for index in selected]
    if runtime_ids != val_ids:
        raise RuntimeError('runtime validation row order differs from manifest order')
    if len(selected) != 120 or np.unique(selected).size != 120:
        raise RuntimeError('runtime validation split is not exactly 120 unique rows')
    if set(role_values[selected].tolist()) != {'optimization'}:
        raise RuntimeError('runtime validation rows have unexpected roles')
    if np.any(split_values == 'development_diagnostic'):
        raise RuntimeError('runtime D1 contains development diagnostic rows')
    checks['runtime_split'] = {
        'selected_indices': selected.tolist(),
        'ordered_graph_ids_sha256': sha256_bytes(('\n'.join(runtime_ids) + '\n').encode('utf-8')),
        'roles': sorted(set(role_values[selected].tolist())),
        'unique_rows': int(np.unique(selected).size),
    }

    checks['completion_exit_review'] = {
        'requirement': 'successful recovery run completes exactly 2500 optimizer steps, saves the step-2500 checkpoint, writes a completed manifest, and exits 0',
        'r001_wrapper_exit_code': None,
        'r001_scheduler_last_task_result': 0,
        'r001_interpretation': 'The wrapper ExitCode was not captured before the process handle closed; the native Task Scheduler LastTaskResult=0 is the OS task exit status. The completed manifest, step-2500 stdout, and 16-entry optimizer state independently satisfy the frozen completion contract. Historical evidence is not rewritten.',
        'direct_process_exit_unavailable': False,
        'eligibility_blocker': False,
    }
    checks['status'] = 'PASS_READY_FOR_HELDOUT_AUTHORIZATION'
    output = ROOT / 'results/phase1a/recovery_evaluation/preflight.json'
    if output.exists():
        raise FileExistsError(output)
    output.write_bytes((json.dumps(checks, indent=2, sort_keys=True) + '\n').encode('utf-8'))
    print(json.dumps({'preflight': str(output), 'status': checks['status'], 'checkpoint_sha256': {str(k): v['sha256'] for k, v in CHECKPOINTS.items()}}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())