#!/usr/bin/env python
"""Build the machine-readable three-seed recovery execution evidence manifest."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch

ROOT = Path.cwd()
OUT = ROOT / 'results/phase1a/recovery_preparation'
RUNS = [
    ('R001', 42, 'recovery-r001', 'authorization/phase1a_recovery_r001.json'),
    ('R002', 43, 'recovery-r002', 'authorization/phase1a_recovery_r002.json'),
    ('R003', 44, 'recovery-r003', 'authorization/phase1a_recovery_r003.json'),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_lf(path: Path, text: str) -> None:
    path.write_bytes(text.encode('utf-8'))


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def metric(analysis, role, name):
    return analysis['splits'][role][name]


def main() -> int:
    protocol_path = ROOT / 'configs/phase1a/proposed_protocol_v0.5.0.json'
    protocol = load(protocol_path)
    protocol_hash = sha256(protocol_path)
    runs = []
    comparison_rows = []
    curves = []
    artifact_hashes = {}
    checkpoint_bytes = 0
    total_wall = 0.0
    total_training = 0.0
    for label, seed, directory, auth_rel in RUNS:
        run_dir = ROOT / 'results/phase1a' / directory
        auth_path = ROOT / auth_rel
        manifest_path = run_dir / 'run_manifest.json'
        selection_path = run_dir / 'checkpoint_selection.json'
        events_path = run_dir / 'events.jsonl'
        analysis_path = run_dir / 'analysis.json'
        array_path = run_dir / 'per_graph_arrays.npz'
        checkpoint_path = run_dir / 'checkpoint.pt'
        command_path = OUT / 'launch' / directory.replace('recovery-', '') / 'command_run.json'
        manifest = load(manifest_path)
        selection = load(selection_path)
        command = load(command_path)
        analysis = load(analysis_path)
        authorization = load(auth_path)
        events = [json.loads(line) for line in events_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        optimizer_state = checkpoint.get('optimizer', {}).get('state', {})
        optimizer_steps = sorted({int(value['step'].item()) for value in optimizer_state.values() if 'step' in value})
        assert manifest['status'] == 'completed'
        assert int(manifest['steps']) == 2500
        assert int(manifest['checkpoint_step']) == 2500
        assert int(manifest['parameter_count']) == 42498
        assert int(checkpoint['step']) == 2500
        assert int(checkpoint['seed']) == seed
        assert optimizer_steps == [2500]
        assert len(optimizer_state) == 16
        assert manifest['protocol_sha256'] == protocol_hash
        assert manifest['training_view_content_sha256'] == '654f84b37f625767a060b5c479ba486a535d11c2b6b52a24d973c788b209953c'
        assert manifest['training_view_manifest_sha256'] == '3724c4826b33d1f2595fb812991f389d2bb984cd852729b14e8084f3215c83fa'
        assert manifest['dataset_manifest_sha256'] == 'eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c'
        assert manifest['evaluation_points'] == [500, 1000, 1500, 2000, 2500]
        assert manifest['ood_accessed'] is False
        assert command['exit_code'] == 0 or command.get('task_last_result') == 0
        assert command['seed'] == seed
        assert command['thread_env'] == {'MKL_NUM_THREADS': '8', 'OMP_NUM_THREADS': '8', 'CUDA_VISIBLE_DEVICES': '-1'}
        assert analysis['optimizer_steps_performed'] == 0
        assert analysis['checkpoint_step'] == 2500
        assert analysis['optimizer_step_values'] == [2500]
        assert analysis['view_content_sha256'] == manifest['training_view_content_sha256']
        assert set(analysis['splits']) == {'optimization', 'internal_tune'}
        assert len(analysis['per_graph']['optimization']) == 192
        assert len(analysis['per_graph']['internal_tune']) == 48
        assert all(graph['role'] in {'optimization', 'internal_tune'} for role in analysis['per_graph'].values() for graph in role)
        assert all(graph['family'] for role in analysis['per_graph'].values() for graph in role)
        assert len(events) == 5
        assert [int(event['step']) for event in events] == [500, 1000, 1500, 2000, 2500]
        for event in events:
            curves.append({'run': label, 'seed': seed, 'step': int(event['step']), 'train_loss': event['train_loss'], 'internal_tune_loss': event['internal_tune_loss'], 'internal_tune_graph_exact_first_reach': event['graph_exact_first_reach'], 'internal_tune_raw_balanced_visited_accuracy': event['raw_balanced_visited_accuracy']})
        checkpoint_bytes += checkpoint_path.stat().st_size
        total_wall += float(command['command_wall_seconds'])
        total_training += float(manifest['elapsed_seconds'])
        run_record = {
            'run': label,
            'seed': seed,
            'status': 'COMPLETED',
            'steps': int(manifest['steps']),
            'required_steps': int(manifest['required_completion_steps']),
            'checkpoint_step': int(manifest['checkpoint_step']),
            'checkpoint_policy': manifest['checkpoint_policy'],
            'parameter_count': int(manifest['parameter_count']),
            'early_stopped': bool(manifest['early_stopped']),
            'fixed_budget': bool(manifest['fixed_budget']),
            'evaluation_points': manifest['evaluation_points'],
            'ood_accessed': bool(manifest['ood_accessed']),
            'command_wall_seconds': float(command['command_wall_seconds']),
            'training_elapsed_seconds': float(manifest['elapsed_seconds']),
            'observed_peak_working_set_bytes': int(command['observed_peak_working_set_bytes']),
            'exit_code': int(command['exit_code']),
            'task_name': command['task_name'],
            'started_at': command['started_at'],
            'finished_at': command['finished_at'],
            'thread_environment': command['thread_env'],
            'execution_environment': manifest['execution_environment'],
            'max_cuda_allocated_bytes': int(manifest['max_cuda_allocated_bytes']),
            'checkpoint': str(checkpoint_path.relative_to(ROOT)),
            'checkpoint_sha256': sha256(checkpoint_path),
            'checkpoint_bytes': checkpoint_path.stat().st_size,
            'run_manifest_sha256': sha256(manifest_path),
            'checkpoint_selection_sha256': sha256(selection_path),
            'events_sha256': sha256(events_path),
            'analysis_sha256': sha256(analysis_path),
            'per_graph_arrays_sha256': sha256(array_path),
            'authorization': auth_rel,
            'authorization_sha256': sha256(auth_path),
            'optimizer_state_entries': len(optimizer_state),
            'optimizer_step_values': optimizer_steps,
        }
        runs.append(run_record)
        for role in ('optimization', 'internal_tune'):
            split = analysis['splits'][role]
            comparison_rows.append({
                'run': label,
                'seed': seed,
                'role': role,
                'graphs': split['graphs'],
                'graph_exact_first_reach': split['graph_exact_first_reach']['exact'],
                'graph_exact_first_reach_total': split['graph_exact_first_reach']['total'],
                'graph_exact_first_reach_rate': split['graph_exact_first_reach']['rate'],
                'oracle_corrected_balanced_visited_accuracy': split['oracle_corrected_balanced_visited_accuracy']['balanced_accuracy'],
                'autonomous_raw_balanced_visited_accuracy': split['autonomous_raw_balanced_visited_accuracy']['balanced_accuracy'],
                'autonomous_corrected_balanced_visited_accuracy': split['autonomous_corrected_balanced_visited_accuracy']['balanced_accuracy'],
                'oracle_derived_frontier_f1': split['oracle_derived_frontier']['f1'],
                'autonomous_derived_frontier_f1': split['autonomous_derived_frontier']['f1'],
                'oracle_auxiliary_frontier_f1': split['oracle_auxiliary_frontier']['f1'],
                'autonomous_auxiliary_frontier_f1': split['autonomous_auxiliary_frontier']['f1'],
                'autonomous_convergence_exact': split['convergence_agreement']['exact'],
                'autonomous_convergence_total': split['convergence_agreement']['total'],
                'autonomous_convergence_agreement': split['convergence_agreement']['agreement'],
                'premature': split['autonomous_reach_errors']['premature'],
                'delayed': split['autonomous_reach_errors']['delayed'],
                'missed': split['autonomous_reach_errors']['missed'],
                'reachable_nodes': split['autonomous_reach_errors']['reachable_nodes'],
                'unreachable_nodes': split['unreachable']['unreachable_nodes'],
                'unreachable_false_positives': split['unreachable']['false_positives'],
                'unreachable_false_positive_rate': split['unreachable']['rate'],
                'oracle_monotonicity_interventions': split['monotonicity_interventions']['oracle']['count'],
                'autonomous_monotonicity_interventions': split['monotonicity_interventions']['autonomous']['count'],
                'selected_checkpoint_loss_total': split['selected_checkpoint_loss']['total'],
                'selected_checkpoint_loss_visited': split['selected_checkpoint_loss']['visited'],
                'selected_checkpoint_loss_frontier': split['selected_checkpoint_loss']['frontier'],
            })
        for path in sorted(run_dir.glob('*')):
            if path.is_file():
                artifact_hashes[str(path.relative_to(ROOT))] = sha256(path)
    for path in sorted((OUT / 'launch').rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
            artifact_hashes[str(path.relative_to(ROOT))] = sha256(path)
    for path in sorted((OUT / 'quality').glob('*')):
        if path.is_file():
            artifact_hashes[str(path.relative_to(ROOT))] = sha256(path)
    for _, _, _, auth_rel in RUNS:
        path = ROOT / auth_rel
        artifact_hashes[str(path.relative_to(ROOT))] = sha256(path)
    dataset_manifest = load(ROOT / 'data/phase1a/v0.4.1-d1-train-view/manifest.json')
    parent_manifest = load(ROOT / 'data/phase1a/v0.4.1-d1/manifest.json')
    scheduler = load(OUT / 'scheduler_execution.json')
    quality = load(OUT / 'quality/quality.json')
    comparison = {
        'status': 'COMPLETE_THREE_OF_THREE',
        'roles': ['optimization', 'internal_tune'],
        'rows': comparison_rows,
        'run_role_rows': len(comparison_rows),
        'graphs_per_run': 240,
        'all_run_role_rows_exact': all(row['graph_exact_first_reach'] == row['graph_exact_first_reach_total'] for row in comparison_rows),
        'all_training_graphs_exact_per_run': all(len([row for row in comparison_rows if row['run'] == label and row['graph_exact_first_reach'] == row['graph_exact_first_reach_total']]) == 2 for label, _, _, _ in RUNS),
        'note': 'All rows are training-view metrics only; no held-out or OOD target was read.',
    }
    payload = {
        'campaign': 'Phase 1A-R fixed-budget recovery',
        'execution_status': 'COMPLETE_3_OF_3',
        'scientific_status': 'EXECUTION_COMPLETE_TRAINING_VIEW_EVIDENCE_ONLY',
        'source_commit': '74391667a752f08b8a54cc645f46f77d4db05009',
        'implementation_commit': '331e87b81377d873f21a5e93b3b91f7f67115072',
        'protocol': {'path': 'configs/phase1a/proposed_protocol_v0.5.0.json', 'sha256': protocol_hash, 'bytes': protocol_path.stat().st_size},
        'runs': runs,
        'comparison': comparison,
        'learning_curves': curves,
        'counters': {
            'historical_launches': 5,
            'historical_confirmed_optimizer_steps': 12500,
            'historical_upper_bound_optimizer_steps': 13500,
            'recovery_launches': 3,
            'recovery_confirmed_optimizer_steps': 7500,
            'cumulative_launches': 8,
            'cumulative_confirmed_optimizer_steps': 20000,
            'cumulative_upper_bound_optimizer_steps': 21000,
            'accepted_formal_graph_instances': 372,
            'formal_neural_iid_evaluations': 0,
            'formal_neural_diagnostic_evaluations': 0,
            'gpu_experiments': 0,
            'd2_generations': 0,
            'd3_generations': 0,
            'ood_accesses': 0,
        },
        'budget': {
            'authorized_launches': 3,
            'actual_launches': 3,
            'authorized_steps': 7500,
            'actual_steps': 7500,
            'authorized_wall_seconds_per_run': 1800,
            'authorized_combined_wall_seconds': 5400,
            'sum_command_wall_seconds': clean(total_wall),
            'sum_training_elapsed_seconds': clean(total_training),
            'max_command_wall_seconds': max(run['command_wall_seconds'] for run in runs),
            'max_training_elapsed_seconds': max(run['training_elapsed_seconds'] for run in runs),
            'new_checkpoint_bytes': checkpoint_bytes,
            'new_checkpoint_megabytes': clean(checkpoint_bytes / (1024 * 1024)),
            'checkpoint_limit_bytes': 100 * 1024 * 1024,
            'cpu_math_threads': 8,
            'cpu_only': True,
            'gpu_hidden': True,
            'automatic_retries': 0,
            'resumes': 0,
        },
        'dataset_isolation': {
            'parent_content_sha256': parent_manifest['content_sha256'],
            'parent_manifest_sha256': sha256(ROOT / 'data/phase1a/v0.4.1-d1/manifest.json'),
            'view_content_sha256': dataset_manifest['content_sha256'],
            'view_manifest_sha256': sha256(ROOT / 'data/phase1a/v0.4.1-d1-train-view/manifest.json'),
            'view_inputs_sha256': sha256(ROOT / 'data/phase1a/v0.4.1-d1-train-view/inputs.npz'),
            'view_targets_sha256': sha256(ROOT / 'data/phase1a/v0.4.1-d1-train-view/targets.npz'),
            'view_splits': ['train'],
            'optimization_graphs': 192,
            'internal_tune_graphs': 48,
            'total_graphs': 240,
            'heldout_graphs_accessed': 0,
            'new_generated_graph_instances': 0,
            'ood_accessed': False,
            'heldout_targets_read': False,
        },
        'scheduler': scheduler,
        'quality': quality,
        'authorization': [{'run': label, 'seed': seed, 'path': auth_rel, 'sha256': sha256(ROOT / auth_rel), 'human_approved': True, 'training': True, 'evaluation': False, 'ood_evaluation': False, 'gpu_authorized': False} for label, seed, _, auth_rel in RUNS],
        'gates': {
            'original_g6': 'UNEVALUATED',
            'original_g7': 'UNEVALUATED',
            'recovery_g6': 'UNEVALUATED',
            'recovery_g7': 'UNEVALUATED',
            'heldout_evaluation_authorized': False,
            'new_internal_tune_gate': False,
        },
        'limitations': [
            'All reported neural metrics are in-sample training-view measurements; they do not estimate held-out IID or OOD generalization.',
            'The original E004/E005/E006 campaign remains INCOMPLETE and its G6/G7 remain UNEVALUATED.',
            'Recovery G6/G7 remain UNEVALUATED because no held-out evaluation was authorized.',
            'The internal-tune ranking is descriptive only; the step-2500 final checkpoint was fixed before training.',
        ],
        'artifact_hashes': artifact_hashes,
    }
    comparison_path = OUT / 'three_seed_comparison.json'
    manifest_path = OUT / 'execution_manifest.json'
    write_lf(comparison_path, json.dumps(clean(comparison), indent=2, sort_keys=True, allow_nan=False) + '\n')
    payload['comparison_path'] = str(comparison_path.relative_to(ROOT))
    payload['comparison_sha256'] = sha256(comparison_path)
    payload['artifact_hashes'][str(comparison_path.relative_to(ROOT))] = sha256(comparison_path)
    report_path = OUT / 'EXECUTION_REPORT.md'
    if report_path.exists():
        payload['report'] = {'path': str(report_path.relative_to(ROOT)), 'sha256': sha256(report_path), 'bytes': report_path.stat().st_size}
        payload['artifact_hashes'][str(report_path.relative_to(ROOT))] = sha256(report_path)
    write_lf(manifest_path, json.dumps(clean(payload), indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({'execution_manifest': str(manifest_path), 'comparison': str(comparison_path), 'runs': len(runs), 'rows': len(comparison_rows), 'checkpoint_bytes': checkpoint_bytes, 'total_wall_seconds': total_wall, 'total_training_seconds': total_training}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
