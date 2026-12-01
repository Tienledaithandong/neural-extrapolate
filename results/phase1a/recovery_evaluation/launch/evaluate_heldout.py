#!/usr/bin/env python
"""One-pass held-out evaluation of a frozen Phase 1A-R checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'src'))

from evaluation.phase1a import (
    balanced_visited_accuracy,
    first_error_step,
    first_reach_from_rollout,
    frontier_metrics,
    graph_exact_first_reach,
    monotonicity_intervention_metrics,
    predicted_convergence_agreement,
    reach_error_metrics,
)
from evaluation.phase1a_checkpoint import (
    evaluate_split,
    load_model_checkpoint,
    validate_evaluation_authorization,
)
from models.bfs_mpnn_gru import count_trainable_parameters
from training.losses import bfs_loss
from training.phase1a import Phase1ADataset, make_graph_batch

PROTOCOL_SHA = 'ae33e35f986406478cc1614ca7f30e5fcb96aa0914d42119c3030ec4042eb9dc'
GENERATION_PROTOCOL_SHA = '4f0c7e040c04797633cb6b1f0cea92e0083152bcae4330d1cf4e59a9b7d17b09'
SOURCE_HEAD = '7d26c19aef4c7ecb3e854595a71764cca89bbf51'
D1_CONTENT = 'eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c'
DEFINITIONS_SHA = '50aa786f6da64de26a28de332841fa0bd356c377bfa70d629dd01860f15853cb'
CHECKPOINTS = {
    42: {'experiment': 'R001', 'run': 'recovery-r001', 'sha256': '12d57434f2cc5d7adb76337899129c67d29c310ed6ee127c6eaf6e18f9bf0fc6'},
    43: {'experiment': 'R002', 'run': 'recovery-r002', 'sha256': '72aed54f95ff92f65b72a254551681fc4c9f3599f5a53947858210d13f207fc5'},
    44: {'experiment': 'R003', 'run': 'recovery-r003', 'sha256': 'e4e80da1308ea4988281d00b0413a38071b565f5eddb048f47e0b2df6b4d1128'},
}
VISITED_POSITIVE_WEIGHT = 1.0
FRONTIER_POSITIVE_WEIGHT = 23.155244225672092


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def git_head() -> str:
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return None if math.isnan(number) or math.isinf(number) else number
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, torch.Tensor):
        return clean(value.detach().cpu().tolist())
    return value


def as_float(value: torch.Tensor) -> float:
    return float(value.detach().cpu().item())


def classification_summary(prediction: torch.Tensor, target: torch.Tensor, node_mask: torch.Tensor, time_mask: torch.Tensor) -> dict[str, Any]:
    metrics = balanced_visited_accuracy(prediction, target, node_mask, time_mask)
    total = metrics.true_positive + metrics.true_negative + metrics.false_positive + metrics.false_negative
    ordinary = (metrics.true_positive + metrics.true_negative) / total if total else float('nan')
    return {
        'balanced_accuracy': metrics.balanced_accuracy,
        'ordinary_accuracy': ordinary,
        'true_positive_rate': metrics.true_positive_rate,
        'true_negative_rate': metrics.true_negative_rate,
        'true_positive': metrics.true_positive,
        'true_negative': metrics.true_negative,
        'false_positive': metrics.false_positive,
        'false_negative': metrics.false_negative,
        'eligible_node_rounds': total,
        'valid': metrics.valid,
    }


def frontier_summary(prediction: torch.Tensor, target: torch.Tensor, node_mask: torch.Tensor, time_mask: torch.Tensor, num_nodes: torch.Tensor) -> dict[str, Any]:
    metrics = frontier_metrics(prediction, target, node_mask, time_mask)
    valid = node_mask.unsqueeze(1) & time_mask.unsqueeze(-1)
    target_any = (target.bool() & valid).any(dim=2)
    pred_any = (prediction.bool() & valid).any(dim=2)
    empty_target = (~target_any) & time_mask
    empty_pred = ~pred_any
    empty_total = int(empty_target.sum().item())
    empty_correct = int((empty_target & empty_pred).sum().item())
    terminal_index = (num_nodes - 1).clamp(min=0)
    terminal_target = target_any.gather(1, terminal_index.unsqueeze(1)).squeeze(1)
    terminal_pred = pred_any.gather(1, terminal_index.unsqueeze(1)).squeeze(1)
    terminal_denom = int((~terminal_target).sum().item())
    terminal_correct = int(((~terminal_target) & (~terminal_pred)).sum().item())
    return {
        'precision': metrics.precision,
        'recall': metrics.recall,
        'f1': metrics.f1,
        'true_positive': metrics.true_positive,
        'false_positive': metrics.false_positive,
        'false_negative': metrics.false_negative,
        'valid': metrics.valid,
        'nonempty_target_rounds': int(target_any.sum().item()),
        'nonempty_predicted_rounds': int(pred_any.sum().item()),
        'empty_frontier_accuracy': empty_correct / empty_total if empty_total else float('nan'),
        'empty_frontier_rounds': empty_total,
        'terminal_empty_accuracy': terminal_correct / terminal_denom if terminal_denom else float('nan'),
        'terminal_empty_graphs': terminal_denom,
        'terminal_empty_correct': terminal_correct,
    }


def unreachable_summary(corrected: torch.Tensor, reachable: torch.Tensor, node_mask: torch.Tensor, time_mask: torch.Tensor, num_nodes: torch.Tensor) -> dict[str, Any]:
    valid = node_mask.unsqueeze(1) & time_mask.unsqueeze(-1)
    ever = (corrected.bool() & valid).any(dim=1)
    final = torch.zeros_like(node_mask, dtype=torch.bool)
    for index in range(corrected.size(0)):
        n = int(num_nodes[index].item())
        if n:
            final[index, :n] = corrected[index, n - 1, :n].bool()
    unreachable = node_mask & ~reachable
    total = int(unreachable.sum().item())
    ever_fp = int((ever & unreachable).sum().item())
    final_fp = int((final & unreachable).sum().item())
    return {
        'unreachable_nodes': total,
        'ever_false_positives': ever_fp,
        'ever_rate': ever_fp / total if total else float('nan'),
        'final_false_positives': final_fp,
        'final_rate': final_fp / total if total else float('nan'),
    }


def per_graph_error_summary(predicted: torch.Tensor, target: torch.Tensor, reachable: torch.Tensor, node_mask: torch.Tensor) -> dict[str, Any]:
    metrics = reach_error_metrics(predicted, target, reachable, node_mask)
    return {
        'premature': metrics.premature,
        'delayed': metrics.delayed,
        'missed': metrics.missed,
        'exact': metrics.exact,
        'reachable_nodes': metrics.reachable_nodes,
    }


def first_error_values(corrected: torch.Tensor, target: torch.Tensor, node_mask: torch.Tensor, time_mask: torch.Tensor) -> torch.Tensor:
    return first_error_step(corrected, target, node_mask, time_mask)


def first_error_summary(values: torch.Tensor) -> dict[str, Any]:
    observed = [int(value) for value in values.tolist() if int(value) >= 0]
    total = int(values.numel())
    if not observed:
        return {
            'graphs_with_error': 0,
            'graphs_without_error': total,
            'minimum_step': None,
            'median_step': None,
            'maximum_step': None,
            'histogram': {'none': total},
        }
    ordered = sorted(observed)
    middle = len(ordered) // 2
    median = float(ordered[middle]) if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2.0
    histogram = {'none': total - len(observed)}
    for value in ordered:
        histogram[str(value)] = histogram.get(str(value), 0) + 1
    return {
        'graphs_with_error': len(observed),
        'graphs_without_error': total - len(observed),
        'minimum_step': ordered[0],
        'median_step': median,
        'maximum_step': ordered[-1],
        'histogram': histogram,
    }


def round_metrics(prediction: torch.Tensor, target: torch.Tensor, node_mask: torch.Tensor, time_mask: torch.Tensor) -> dict[str, Any]:
    rows = []
    for step in range(prediction.size(1)):
        pred = prediction[:, step, :].bool()
        truth = target[:, step, :].bool()
        valid = node_mask & time_mask[:, step].unsqueeze(1)
        tp = int((pred & truth & valid).sum().item())
        tn = int((~pred & ~truth & valid).sum().item())
        fp = int((pred & ~truth & valid).sum().item())
        fn = int((~pred & truth & valid).sum().item())
        eligible = int(valid.sum().item())
        positive = tp + fn
        negative = tn + fp
        hamming = (fp + fn) / eligible if eligible else float('nan')
        balanced = 0.5 * (fn / positive + fp / negative) if positive and negative else float('nan')
        rows.append({
            'round': step + 1,
            'eligible_node_rounds': eligible,
            'hamming_error': hamming,
            'balanced_error': balanced,
            'true_positive': tp,
            'true_negative': tn,
            'false_positive': fp,
            'false_negative': fn,
            'positive_support': positive,
            'negative_support': negative,
        })
    balanced_rows = [row for row in rows if row['balanced_error'] == row['balanced_error']]
    hamming_rows = [row for row in rows if row['hamming_error'] == row['hamming_error']]
    middle = len(balanced_rows) // 2
    return {
        'per_round': rows,
        'mean_balanced_error': sum(row['balanced_error'] for row in balanced_rows) / len(balanced_rows) if balanced_rows else float('nan'),
        'balanced_round_count': len(balanced_rows),
        'first_balanced_round': balanced_rows[0] if balanced_rows else None,
        'middle_balanced_round': balanced_rows[middle] if balanced_rows else None,
        'final_balanced_round': balanced_rows[-1] if balanced_rows else None,
        'mean_hamming_error': sum(row['hamming_error'] for row in hamming_rows) / len(hamming_rows) if hamming_rows else float('nan'),
        'total_eligible_node_rounds': sum(row['eligible_node_rounds'] for row in rows),
    }


def convergence_steps(derived_frontier: torch.Tensor, time_mask: torch.Tensor) -> torch.Tensor:
    active = derived_frontier.any(dim=2)
    sentinel = derived_frontier.size(1) + 1
    predicted = torch.full((derived_frontier.size(0),), sentinel, dtype=torch.long, device=derived_frontier.device)
    for step in range(derived_frontier.size(1)):
        first_empty = (predicted == sentinel) & (~active[:, step]) & time_mask[:, step]
        predicted[first_empty] = step + 1
    return predicted


def convergence_summary(predicted_step: torch.Tensor, target_step: torch.Tensor) -> dict[str, Any]:
    exact = int((predicted_step == target_step).sum().item())
    total = int(predicted_step.numel())
    return {'exact': exact, 'total': total, 'agreement': exact / total if total else float('nan')}


def state_error_count(prediction: torch.Tensor, target: torch.Tensor, node_mask: torch.Tensor, time_mask: torch.Tensor) -> int:
    valid = node_mask.unsqueeze(1) & time_mask.unsqueeze(-1)
    return int(((prediction.bool() != target.bool()) & valid).sum().item())


def state_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode('utf-8'))
        digest.update(str(tuple(tensor.shape)).encode('ascii'))
        digest.update(str(tensor.dtype).encode('ascii'))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def optimizer_digest(optimizer_state: dict[Any, Any]) -> str:
    digest = hashlib.sha256()
    for parameter_index in sorted(optimizer_state):
        state = optimizer_state[parameter_index]
        digest.update(str(parameter_index).encode('ascii'))
        for key in sorted(state):
            value = state[key]
            digest.update(str(key).encode('utf-8'))
            if isinstance(value, torch.Tensor):
                tensor = value.detach().cpu().contiguous()
                digest.update(str(tuple(tensor.shape)).encode('ascii'))
                digest.update(str(tensor.dtype).encode('ascii'))
                digest.update(tensor.numpy().tobytes())
            else:
                digest.update(repr(value).encode('utf-8'))
    return digest.hexdigest()


class MemoryMonitor:
    def __init__(self, interval_seconds: float = 0.01) -> None:
        self.process = psutil.Process()
        self.interval_seconds = interval_seconds
        self.peak = int(self.process.memory_info().rss)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop_event.wait(self.interval_seconds):
            self.peak = max(self.peak, int(self.process.memory_info().rss))

    def start(self) -> None:
        self.thread.start()

    def finish(self) -> int:
        self.stop_event.set()
        self.thread.join(timeout=2.0)
        self.peak = max(self.peak, int(self.process.memory_info().rss))
        return self.peak


def validate_scope(protocol: dict[str, Any], protocol_hash: str, authorization: dict[str, Any], definitions: dict[str, Any], seed: int, preflight: dict[str, Any]) -> dict[str, Any]:
    if definitions['protocol_sha256'] != protocol_hash:
        raise RuntimeError('metric definition protocol hash mismatch')
    if sha256(ROOT / 'results/phase1a/recovery_evaluation/evaluation_definitions.json') != DEFINITIONS_SHA:
        raise RuntimeError('metric definition bytes changed')
    if git_head() != SOURCE_HEAD:
        raise RuntimeError('approved source HEAD changed')
    if preflight['status'] != 'PASS_READY_FOR_HELDOUT_AUTHORIZATION':
        raise RuntimeError('preflight did not pass')
    validate_evaluation_authorization(protocol, protocol_hash, authorization, split='validation_iid', seed=seed)
    if authorization.get('training') is not False or authorization.get('training_authorized') is not False:
        raise RuntimeError('authorization is not evaluation-only')
    if authorization.get('authorized_runs') != 0 or authorization.get('authorized_evaluation_runs') != 3:
        raise RuntimeError('authorization run budget is not evaluation-only')
    if authorization.get('approved_stages') != ['evaluation'] or authorization.get('stages') != ['evaluation']:
        raise RuntimeError('authorization stages are not evaluation-only')
    if authorization.get('approved_splits') != ['validation_iid']:
        raise RuntimeError('authorization split scope changed')
    if authorization.get('gpu_authorized') is not False or authorization.get('device') != 'cpu' or authorization.get('precision') != 'FP32':
        raise RuntimeError('authorization is not CPU FP32')
    for key in ('ood_evaluation', 'ood_generation', 'diagnostic_evaluation', 'd2_d3_generation', 'predictor_fitting'):
        if authorization.get(key) is not False:
            raise RuntimeError(f'authorization scope is not false for {key}')
    if authorization.get('max_optimizer_steps') != 0 or authorization.get('training') is not False:
        raise RuntimeError('authorization permits optimizer work')
    if authorization.get('metric_definitions_sha256') != DEFINITIONS_SHA:
        raise RuntimeError('authorization does not bind the frozen metric definitions')
    if authorization.get('dataset_generation_protocol_sha256') != GENERATION_PROTOCOL_SHA:
        raise RuntimeError('authorization generation protocol mismatch')
    if protocol['recovery_evaluation']['graphs'] != 120 or protocol['recovery_evaluation']['thresholds'] != {'g6_balanced_visited_accuracy_min': 0.98, 'g7_graph_exact_first_reach_min': 0.9}:
        raise RuntimeError('protocol recovery evaluation definition changed')
    expected = CHECKPOINTS[seed]
    if authorization['checkpoint_sha256_by_seed'].get(str(seed)) != expected['sha256']:
        raise RuntimeError('authorization checkpoint hash mismatch')
    approved_by_seed = {int(item['seed']): item for item in authorization['approved_checkpoints']}
    if approved_by_seed.get(seed, {}).get('sha256') != expected['sha256'] or approved_by_seed.get(seed, {}).get('checkpoint_step') != 2500:
        raise RuntimeError('authorization approved checkpoint record mismatch')
    if authorization['heldout_split']['name'] != 'validation_iid' or authorization['heldout_split']['count'] != 120:
        raise RuntimeError('authorization held-out split mismatch')
    if authorization['heldout_split']['ordered_graph_ids_sha256'] != preflight['runtime_split']['ordered_graph_ids_sha256']:
        raise RuntimeError('authorization held-out ordered identity mismatch')
    return expected


def subgroup_summary(indices: list[int], arrays: dict[str, torch.Tensor], rows: list[dict[str, Any]]) -> dict[str, Any]:
    index = torch.as_tensor(indices, dtype=torch.long)
    node_mask = arrays['node_mask'][index]
    time_mask = arrays['time_mask'][index]
    target_visited = arrays['target_visited'][index]
    target_frontier = arrays['target_frontier'][index]
    oracle_raw = arrays['oracle_raw_visited'][index]
    oracle_corrected = arrays['oracle_corrected_visited'][index]
    autonomous_raw = arrays['autonomous_raw_visited'][index]
    autonomous_corrected = arrays['autonomous_corrected_visited'][index]
    autonomous_frontier = arrays['autonomous_derived_frontier'][index]
    oracle_reach = arrays['first_reach_oracle_raw'][index]
    autonomous_reach = arrays['first_reach_autonomous'][index]
    target_reach = arrays['first_reach_target'][index]
    reachable = arrays['reachable'][index]
    exact = graph_exact_first_reach(autonomous_reach, target_reach, node_mask)
    exact_oracle = graph_exact_first_reach(oracle_reach, target_reach, node_mask)
    first_errors = first_error_values(autonomous_corrected, target_visited, node_mask, time_mask)
    observed_errors = [int(value) for value in first_errors.tolist() if int(value) >= 0]
    reach_metrics = reach_error_metrics(autonomous_reach, target_reach, reachable, node_mask)
    unreachable = unreachable_summary(autonomous_corrected, reachable, node_mask, time_mask, arrays['num_nodes'][index])
    interventions = monotonicity_intervention_metrics(arrays['autonomous_interventions'][index], node_mask, time_mask)
    transition = round_metrics(oracle_raw, target_visited, node_mask, time_mask)
    return {
        'graphs': len(indices),
        'autonomous_graph_exact': int(exact.sum().item()),
        'autonomous_graph_exact_rate': as_float(exact.float().mean()),
        'oracle_raw_graph_exact': int(exact_oracle.sum().item()),
        'oracle_raw_graph_exact_rate': as_float(exact_oracle.float().mean()),
        'oracle_raw_balanced_accuracy': classification_summary(oracle_raw, target_visited, node_mask, time_mask)['balanced_accuracy'],
        'oracle_corrected_balanced_accuracy': classification_summary(oracle_corrected, target_visited, node_mask, time_mask)['balanced_accuracy'],
        'autonomous_raw_balanced_accuracy': classification_summary(autonomous_raw, target_visited, node_mask, time_mask)['balanced_accuracy'],
        'autonomous_corrected_balanced_accuracy': classification_summary(autonomous_corrected, target_visited, node_mask, time_mask)['balanced_accuracy'],
        'oracle_transition_balanced_error_mean': transition['mean_balanced_error'],
        'oracle_transition_balanced_rounds': transition['balanced_round_count'],
        'autonomous_frontier_f1': frontier_summary(autonomous_frontier, target_frontier, node_mask, time_mask, arrays['num_nodes'][index])['f1'],
        'reach_errors': {
            'premature': reach_metrics.premature,
            'delayed': reach_metrics.delayed,
            'missed': reach_metrics.missed,
            'exact': reach_metrics.exact,
            'reachable_nodes': reach_metrics.reachable_nodes,
        },
        'unreachable_nodes': unreachable['unreachable_nodes'],
        'unreachable_ever_false_positives': unreachable['ever_false_positives'],
        'unreachable_final_false_positives': unreachable['final_false_positives'],
        'monotonicity_interventions': int(interventions['count']),
        'monotonicity_eligible_node_rounds': int(interventions['eligible_node_rounds']),
        'graphs_with_autonomous_error': int((~exact).sum().item()),
        'first_error_observed_graphs': len(observed_errors),
        'mean_first_error_step_observed': float(np.mean(observed_errors)) if observed_errors else None,
        'failed_graph_ids': [rows[graph_position]['graph_id'] for local, graph_position in enumerate(indices) if not bool(exact[local].item())],
        'mean_num_nodes': float(np.mean([rows[graph_position]['num_nodes'] for graph_position in indices])),
        'mean_bfs_depth': float(np.mean([rows[graph_position]['bfs_depth'] for graph_position in indices])),
    }


def build_subgroups(rows: list[dict[str, Any]], arrays: dict[str, torch.Tensor]) -> dict[str, Any]:
    groups: dict[str, dict[str, list[int]]] = {
        'family': {},
        'node_count_bin': {},
        'bfs_depth_bin': {},
        'reachability_fraction_bin': {},
        'directedness': {},
    }
    for position, row in enumerate(rows):
        family = row['family']
        groups['family'].setdefault(family, []).append(position)
        nodes = row['num_nodes']
        size_label = '8-15' if nodes <= 15 else '16-23' if nodes <= 23 else '24-31' if nodes <= 31 else '32'
        groups['node_count_bin'].setdefault(size_label, []).append(position)
        depth = row['bfs_depth']
        depth_label = '1-2' if depth <= 2 else '3-4' if depth <= 4 else '5-6' if depth <= 6 else '7-8'
        groups['bfs_depth_bin'].setdefault(depth_label, []).append(position)
        fraction = row['reachability_fraction']
        fraction_label = '1.0' if fraction >= 1.0 else '0.75-<1.0' if fraction >= 0.75 else '0.5-<0.75' if fraction >= 0.5 else '<0.5'
        groups['reachability_fraction_bin'].setdefault(fraction_label, []).append(position)
        groups['directedness'].setdefault('directed' if row['directed'] else 'undirected', []).append(position)
    output: dict[str, list[dict[str, Any]]] = {}
    for group_name, members in groups.items():
        output[group_name] = []
        for label in sorted(members):
            summary = subgroup_summary(members[label], arrays, rows)
            summary['label'] = label
            output[group_name].append(summary)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True, choices=[42, 43, 44])
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(8)
    if torch.get_num_threads() != 8 or torch.get_num_interop_threads() != 8:
        raise RuntimeError('effective torch thread counts are not 8/8')
    if torch.cuda.is_available():
        raise RuntimeError('CUDA is visible during a CPU-only evaluation')
    seed = args.seed
    expected = CHECKPOINTS[seed]
    experiment = expected['experiment']
    output_path = ROOT / f'results/phase1a/recovery_evaluation/evaluation_{experiment.lower()}.json'
    array_path = ROOT / f'results/phase1a/recovery_evaluation/per_graph_{experiment.lower()}.npz'
    if output_path.exists() or array_path.exists():
        raise FileExistsError(f'{output_path} or {array_path} already exists')
    monitor = MemoryMonitor()
    monitor.start()
    overall_start = time.perf_counter()
    protocol_path = ROOT / 'configs/phase1a/proposed_protocol_v0.5.0.json'
    authorization_path = ROOT / 'authorization/phase1a_recovery_heldout_v0.5.0.json'
    protocol = load_json(protocol_path)
    authorization = load_json(authorization_path)
    definitions = load_json(ROOT / 'results/phase1a/recovery_evaluation/evaluation_definitions.json')
    preflight = load_json(ROOT / 'results/phase1a/recovery_evaluation/preflight.json')
    if sha256(protocol_path) != PROTOCOL_SHA:
        raise RuntimeError('protocol bytes changed')
    expected = validate_scope(protocol, PROTOCOL_SHA, authorization, definitions, seed, preflight)
    authorization_sha = sha256(authorization_path)
    definitions_sha = sha256(ROOT / 'results/phase1a/recovery_evaluation/evaluation_definitions.json')
    dataset_dir = ROOT / 'data/phase1a/v0.4.1-d1'
    checkpoint_path = ROOT / f"results/phase1a/{expected['run']}/checkpoint.pt"
    if sha256(checkpoint_path) != expected['sha256']:
        raise RuntimeError('checkpoint bytes do not match the approved hash')
    data_start = time.perf_counter()
    dataset = Phase1ADataset.load(dataset_dir, protocol_sha256=GENERATION_PROTOCOL_SHA)
    if dataset.manifest['protocol_sha256'] != GENERATION_PROTOCOL_SHA:
        raise RuntimeError('dataset generation protocol mismatch')
    if dataset.manifest['content_sha256'] != D1_CONTENT:
        raise RuntimeError('dataset content hash mismatch')
    indices = dataset.indices('validation_iid')
    if indices.size != 120:
        raise RuntimeError('validation_iid is not exactly 120 rows')
    graph_ids = [str(value) for value in dataset.inputs['graph_id'][indices]]
    if graph_ids != authorization['heldout_split']['ordered_graph_ids']:
        raise RuntimeError('runtime held-out graph identity differs from authorization')
    ids_hash = sha256_bytes(('\n'.join(graph_ids) + '\n').encode('utf-8'))
    if ids_hash != preflight['runtime_split']['ordered_graph_ids_sha256']:
        raise RuntimeError('held-out ordered identity hash mismatch')
    if set(dataset.inputs['role'][indices].tolist()) != {'optimization'}:
        raise RuntimeError('unexpected held-out role')
    if set(dataset.inputs['split'][indices].tolist()) != {'validation_iid'}:
        raise RuntimeError('unexpected held-out split')
    data_seconds = time.perf_counter() - data_start
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if payload.get('step') != 2500 or payload.get('seed') != seed or payload.get('stage') != 'main':
        raise RuntimeError('checkpoint metadata mismatch')
    if payload.get('protocol_sha256') != PROTOCOL_SHA or payload.get('dataset_manifest_sha256') != D1_CONTENT:
        raise RuntimeError('checkpoint dataset/protocol identity mismatch')
    optimizer_state = payload['optimizer']['state']
    optimizer_steps = sorted({int(value['step'].item()) for value in optimizer_state.values() if 'step' in value})
    if len(optimizer_state) != 16 or optimizer_steps != [2500]:
        raise RuntimeError('checkpoint optimizer state mismatch')
    before_parameter_digest = state_digest(payload['model'])
    before_optimizer_digest = optimizer_digest(optimizer_state)
    model, checkpoint_step = load_model_checkpoint(
        checkpoint_path,
        expected_protocol_sha256=PROTOCOL_SHA,
        expected_dataset_sha256=D1_CONTENT,
    )
    if checkpoint_step != 2500 or count_trainable_parameters(model) != 42498:
        raise RuntimeError('loaded model is not the frozen 42,498-parameter step-2500 checkpoint')
    model_was_training = model.training
    batch = make_graph_batch(dataset, indices, device=torch.device('cpu'))
    if int(batch.num_nodes.numel()) != 120 or int(batch.num_nodes.max().item()) != 32:
        raise RuntimeError('unexpected held-out batch dimensions')
    captured: dict[str, Any] = {}
    original_forward = model.forward

    def recording_forward(*forward_args: Any, **forward_kwargs: Any) -> Any:
        result = original_forward(*forward_args, **forward_kwargs)
        mode = forward_kwargs.get('mode')
        if not isinstance(mode, str):
            raise TypeError('evaluation forward call is missing a string mode')
        captured[mode] = result
        return result

    object.__setattr__(model, 'forward', recording_forward)
    forward_start = time.perf_counter()
    try:
        canonical = evaluate_split(
            model,
            dataset,
            'validation_iid',
            seed=seed,
            checkpoint_step=checkpoint_step,
            device=torch.device('cpu'),
        )
    finally:
        object.__setattr__(model, 'forward', original_forward)
    forward_seconds = time.perf_counter() - forward_start
    if set(captured) != {'oracle_conditioned', 'autonomous'}:
        raise RuntimeError(f'unexpected captured modes: {sorted(captured)}')
    oracle = captured['oracle_conditioned']
    autonomous = captured['autonomous']
    target_visited = batch.visited[:, 1:, :]
    target_frontier = batch.frontier[:, 1:, :]
    time_mask = batch.time_mask[:, 1:]
    node_mask = batch.node_mask
    canonical_g6 = balanced_visited_accuracy(oracle.raw_visited, target_visited, node_mask, time_mask)
    if bool(canonical_g6.valid) != bool(canonical.g6_valid):
        raise RuntimeError('captured oracle class support does not match the canonical evaluator')
    if canonical_g6.valid and not math.isclose(float(canonical_g6.balanced_accuracy), float(canonical.g6_raw_balanced_accuracy), rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError('captured oracle raw accuracy does not match the canonical evaluator')
    predicted_first = first_reach_from_rollout(autonomous.initial_visited, autonomous.corrected_visited, batch.num_nodes)
    exact = graph_exact_first_reach(predicted_first, batch.first_reach, node_mask)
    if int(exact.sum().item()) != int(canonical.g7_graphs_exact) or int(exact.numel()) != int(canonical.graphs):
        raise RuntimeError('captured autonomous exactness does not match the canonical evaluator')
    oracle_raw_first = first_reach_from_rollout(oracle.initial_visited, oracle.raw_visited, batch.num_nodes)
    oracle_corrected_first = first_reach_from_rollout(oracle.initial_visited, oracle.corrected_visited, batch.num_nodes)
    oracle_raw_exact = graph_exact_first_reach(oracle_raw_first, batch.first_reach, node_mask)
    oracle_corrected_exact = graph_exact_first_reach(oracle_corrected_first, batch.first_reach, node_mask)
    convergence_predicted = convergence_steps(autonomous.derived_frontier, time_mask)
    convergence_existing = predicted_convergence_agreement(autonomous.derived_frontier, batch.convergence_step, time_mask)
    convergence = convergence_summary(convergence_predicted, batch.convergence_step)
    if convergence['exact'] != convergence_existing.exact or convergence['total'] != convergence_existing.total:
        raise RuntimeError('convergence calculation does not match the registered primitive')

    oracle_raw = classification_summary(oracle.raw_visited, target_visited, node_mask, time_mask)
    oracle_corrected = classification_summary(oracle.corrected_visited, target_visited, node_mask, time_mask)
    autonomous_raw = classification_summary(autonomous.raw_visited, target_visited, node_mask, time_mask)
    autonomous_corrected = classification_summary(autonomous.corrected_visited, target_visited, node_mask, time_mask)
    oracle_frontier = frontier_summary(oracle.derived_frontier, target_frontier, node_mask, time_mask, batch.num_nodes)
    oracle_aux_frontier = frontier_summary(oracle.aux_frontier_pred, target_frontier, node_mask, time_mask, batch.num_nodes)
    autonomous_frontier = frontier_summary(autonomous.derived_frontier, target_frontier, node_mask, time_mask, batch.num_nodes)
    autonomous_aux_frontier = frontier_summary(autonomous.aux_frontier_pred, target_frontier, node_mask, time_mask, batch.num_nodes)
    oracle_reach_errors = reach_error_metrics(oracle_raw_first, batch.first_reach, batch.reachable, node_mask)
    autonomous_reach_errors = reach_error_metrics(predicted_first, batch.first_reach, batch.reachable, node_mask)
    oracle_unreachable = unreachable_summary(oracle.corrected_visited, batch.reachable, node_mask, time_mask, batch.num_nodes)
    autonomous_unreachable = unreachable_summary(autonomous.corrected_visited, batch.reachable, node_mask, time_mask, batch.num_nodes)
    oracle_interventions = monotonicity_intervention_metrics(oracle.monotonicity_interventions, node_mask, time_mask)
    autonomous_interventions = monotonicity_intervention_metrics(autonomous.monotonicity_interventions, node_mask, time_mask)
    oracle_first_errors = first_error_values(oracle.corrected_visited, target_visited, node_mask, time_mask)
    autonomous_first_errors = first_error_values(autonomous.corrected_visited, target_visited, node_mask, time_mask)
    oracle_transition = round_metrics(oracle.raw_visited, target_visited, node_mask, time_mask)
    autonomous_rollout = round_metrics(autonomous.corrected_visited, target_visited, node_mask, time_mask)
    oracle_loss = bfs_loss(oracle, batch.visited, batch.frontier, node_mask, batch.time_mask, visited_positive_weight=VISITED_POSITIVE_WEIGHT, frontier_positive_weight=FRONTIER_POSITIVE_WEIGHT)
    autonomous_loss = bfs_loss(autonomous, batch.visited, batch.frontier, node_mask, batch.time_mask, visited_positive_weight=VISITED_POSITIVE_WEIGHT, frontier_positive_weight=FRONTIER_POSITIVE_WEIGHT)
    early_array_path = ROOT / f'results/phase1a/recovery_evaluation/per_graph_{experiment.lower()}_early.npz'
    early_partial_path = ROOT / f'results/phase1a/recovery_evaluation/evaluation_{experiment.lower()}_partial.json'
    early_arrays = {
        'node_mask': node_mask.cpu(),
        'time_mask': time_mask.cpu(),
        'num_nodes': batch.num_nodes.cpu(),
        'target_visited': target_visited.cpu(),
        'target_frontier': target_frontier.cpu(),
        'oracle_raw_visited': oracle.raw_visited.cpu(),
        'oracle_corrected_visited': oracle.corrected_visited.cpu(),
        'oracle_raw_logits': oracle.raw_logits.cpu(),
        'oracle_derived_frontier': oracle.derived_frontier.cpu(),
        'oracle_aux_frontier_pred': oracle.aux_frontier_pred.cpu(),
        'oracle_interventions': oracle.monotonicity_interventions.cpu(),
        'autonomous_raw_visited': autonomous.raw_visited.cpu(),
        'autonomous_corrected_visited': autonomous.corrected_visited.cpu(),
        'autonomous_raw_logits': autonomous.raw_logits.cpu(),
        'autonomous_derived_frontier': autonomous.derived_frontier.cpu(),
        'autonomous_aux_frontier_pred': autonomous.aux_frontier_pred.cpu(),
        'autonomous_interventions': autonomous.monotonicity_interventions.cpu(),
        'first_reach_target': batch.first_reach.cpu(),
        'first_reach_autonomous': predicted_first.cpu(),
        'first_reach_oracle_raw': oracle_raw_first.cpu(),
        'first_reach_oracle_corrected': oracle_corrected_first.cpu(),
        'reachable': batch.reachable.cpu(),
        'convergence_step_target': batch.convergence_step.cpu(),
        'convergence_step_predicted': convergence_predicted.cpu(),
    }
    np.savez_compressed(early_array_path, **{key: value.numpy() for key, value in early_arrays.items()})
    early_partial = {
        'experiment': experiment,
        'seed': seed,
        'checkpoint_sha256': expected['sha256'],
        'split': 'validation_iid',
        'graphs': int(canonical.graphs),
        'gates': {
            'G6': {'pass': bool(canonical.as_dict()['g6_criterion_met']), 'value': float(canonical.g6_raw_balanced_accuracy), 'valid': bool(canonical.g6_valid)},
            'G7': {'pass': bool(canonical.as_dict()['g7_criterion_met']), 'graphs_exact': int(canonical.g7_graphs_exact), 'denominator': int(canonical.graphs)},
        },
        'visited_state': {'oracle_conditioned': {'raw': oracle_raw, 'corrected': oracle_corrected}, 'autonomous': {'raw': autonomous_raw, 'corrected': autonomous_corrected}},
        'frontier': {'oracle_conditioned': {'derived': oracle_frontier, 'auxiliary': oracle_aux_frontier}, 'autonomous': {'derived': autonomous_frontier, 'auxiliary': autonomous_aux_frontier}},
        'reach_errors': {'oracle_conditioned': {'premature': oracle_reach_errors.premature, 'delayed': oracle_reach_errors.delayed, 'missed': oracle_reach_errors.missed, 'exact': oracle_reach_errors.exact, 'reachable_nodes': oracle_reach_errors.reachable_nodes}, 'autonomous': {'premature': autonomous_reach_errors.premature, 'delayed': autonomous_reach_errors.delayed, 'missed': autonomous_reach_errors.missed, 'exact': autonomous_reach_errors.exact, 'reachable_nodes': autonomous_reach_errors.reachable_nodes}},
        'unreachable_false_positives': {'oracle_conditioned': oracle_unreachable, 'autonomous': autonomous_unreachable},
        'monotonicity_interventions': {'oracle_conditioned': oracle_interventions, 'autonomous': autonomous_interventions},
        'first_error_step': {'oracle_conditioned': first_error_summary(oracle_first_errors), 'autonomous': first_error_summary(autonomous_first_errors)},
        'oracle_transition_error_with_latent_carryover': oracle_transition,
        'autonomous_rollout_error': autonomous_rollout,
        'convergence_agreement': {'exact': convergence['exact'], 'total': convergence['total'], 'agreement': convergence['agreement']},
        'evaluation_loss': {'oracle_conditioned': {'total': as_float(oracle_loss.total), 'visited': as_float(oracle_loss.visited), 'frontier': as_float(oracle_loss.frontier)}, 'autonomous': {'total': as_float(autonomous_loss.total), 'visited': as_float(autonomous_loss.visited), 'frontier': as_float(autonomous_loss.frontier)}},
        'note': 'Partial evidence written immediately after the single forward pass, before per-graph evidence serialization.',
    }
    early_partial_path.write_bytes((json.dumps(clean(early_partial), indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))

    per_graph: list[dict[str, Any]] = []
    manifest = dataset.manifest
    manifest_by_id = {item['graph_id']: item for item in manifest['instances']}
    for position, index in enumerate(indices):
        graph_id = str(dataset.inputs['graph_id'][index])
        meta = manifest_by_id[graph_id]
        n = int(batch.num_nodes[position].item())
        target_first = [int(value) for value in batch.first_reach[position, :n].tolist()]
        autonomous_first = [int(value) for value in predicted_first[position, :n].tolist()]
        oracle_raw_values = [int(value) for value in oracle_raw_first[position, :n].tolist()]
        oracle_corrected_values = [int(value) for value in oracle_corrected_first[position, :n].tolist()]
        reachable = batch.reachable[position, :n].bool()
        reachable_count = int(reachable.sum().item())
        unreachable_count = n - reachable_count
        reach_metrics = reach_error_metrics(predicted_first[position:position+1], batch.first_reach[position:position+1], batch.reachable[position:position+1], node_mask[position:position+1])
        final_corrected = autonomous.corrected_visited[position, n - 1, :n].bool()
        ever_corrected = (autonomous.corrected_visited[position, :n, :n].bool() & time_mask[position, :n].unsqueeze(-1)).any(dim=0)
        unreachable_mask = ~reachable
        unreachable_ever = int((ever_corrected & unreachable_mask).sum().item())
        unreachable_final = int((final_corrected & unreachable_mask).sum().item())
        node_valid = node_mask[position, :n].unsqueeze(0).expand(n, n)
        intervention_count = int((autonomous.monotonicity_interventions[position, :n, :n].bool() & node_valid & time_mask[position, :n].unsqueeze(-1)).sum().item())
        first_error_value = int(autonomous_first_errors[position].item())
        oracle_first_error_value = int(oracle_first_errors[position].item())
        target_depth = int(max(target_first[node_index] for node_index in range(n) if reachable[node_index].item())) if reachable_count else 0
        per_graph.append({
            'graph_index': position,
            'graph_id': graph_id,
            'family': str(meta['family']),
            'num_nodes': n,
            'num_arcs': int(meta['num_arcs']),
            'directed': bool(meta['directed']),
            'bfs_depth': target_depth,
            'manifest_actual_depth': int(meta['actual_depth']),
            'manifest_target_depth': int(meta['target_depth']),
            'reachable_nodes': reachable_count,
            'unreachable_nodes': unreachable_count,
            'reachability_fraction': reachable_count / n if n else float('nan'),
            'target_first_reach': target_first,
            'predicted_first_reach': autonomous_first,
            'oracle_raw_first_reach': oracle_raw_values,
            'oracle_corrected_first_reach': oracle_corrected_values,
            'graph_exact': bool(exact[position].item()),
            'oracle_raw_graph_exact': bool(oracle_raw_exact[position].item()),
            'oracle_corrected_graph_exact': bool(oracle_corrected_exact[position].item()),
            'first_error_step': first_error_value if first_error_value >= 0 else None,
            'oracle_first_error_step': oracle_first_error_value if oracle_first_error_value >= 0 else None,
            'raw_state_errors': state_error_count(autonomous.raw_visited[position:position+1], target_visited[position:position+1], node_mask[position:position+1], time_mask[position:position+1]),
            'corrected_state_errors': state_error_count(autonomous.corrected_visited[position:position+1], target_visited[position:position+1], node_mask[position:position+1], time_mask[position:position+1]),
            'oracle_raw_state_errors': state_error_count(oracle.raw_visited[position:position+1], target_visited[position:position+1], node_mask[position:position+1], time_mask[position:position+1]),
            'oracle_corrected_state_errors': state_error_count(oracle.corrected_visited[position:position+1], target_visited[position:position+1], node_mask[position:position+1], time_mask[position:position+1]),
            'reach_errors': {
                'premature': reach_metrics.premature,
                'delayed': reach_metrics.delayed,
                'missed': reach_metrics.missed,
                'exact': reach_metrics.exact,
                'reachable_nodes': reach_metrics.reachable_nodes,
            },
            'unreachable_ever_false_positives': unreachable_ever,
            'unreachable_final_false_positives': unreachable_final,
            'monotonicity_interventions': intervention_count,
            'convergence_target_step': int(batch.convergence_step[position].item()),
            'convergence_predicted_step': int(convergence_predicted[position].item()),
            'convergence_exact': bool(convergence_predicted[position].item() == batch.convergence_step[position].item()),
        })
    metadata = {
        'graph_ids': graph_ids,
        'graph_ids_sha256': ids_hash,
        'families': {row['graph_id']: row['family'] for row in per_graph},
        'directed': {row['graph_id']: row['directed'] for row in per_graph},
    }
    arrays = {
        'node_mask': node_mask.cpu(),
        'time_mask': time_mask.cpu(),
        'num_nodes': batch.num_nodes.cpu(),
        'target_visited': target_visited.cpu(),
        'target_frontier': target_frontier.cpu(),
        'oracle_raw_visited': oracle.raw_visited.cpu(),
        'oracle_corrected_visited': oracle.corrected_visited.cpu(),
        'oracle_raw_logits': oracle.raw_logits.cpu(),
        'oracle_derived_frontier': oracle.derived_frontier.cpu(),
        'oracle_aux_frontier_pred': oracle.aux_frontier_pred.cpu(),
        'oracle_interventions': oracle.monotonicity_interventions.cpu(),
        'autonomous_raw_visited': autonomous.raw_visited.cpu(),
        'autonomous_corrected_visited': autonomous.corrected_visited.cpu(),
        'autonomous_raw_logits': autonomous.raw_logits.cpu(),
        'autonomous_derived_frontier': autonomous.derived_frontier.cpu(),
        'autonomous_aux_frontier_pred': autonomous.aux_frontier_pred.cpu(),
        'autonomous_interventions': autonomous.monotonicity_interventions.cpu(),
        'first_reach_target': batch.first_reach.cpu(),
        'first_reach_autonomous': predicted_first.cpu(),
        'first_reach_oracle_raw': oracle_raw_first.cpu(),
        'first_reach_oracle_corrected': oracle_corrected_first.cpu(),
        'reachable': batch.reachable.cpu(),
        'convergence_step_target': batch.convergence_step.cpu(),
        'convergence_step_predicted': convergence_predicted.cpu(),
    }
    np.savez_compressed(array_path, **{key: value.numpy() for key, value in arrays.items()})
    after_parameter_digest = state_digest(model.state_dict())
    after_optimizer_digest = optimizer_digest(optimizer_state)
    if before_parameter_digest != after_parameter_digest:
        raise RuntimeError('model parameters changed during evaluation')
    if before_optimizer_digest != after_optimizer_digest:
        raise RuntimeError('optimizer state changed during evaluation')
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError('a gradient was retained during no-grad evaluation')
    if sha256(checkpoint_path) != expected['sha256']:
        raise RuntimeError('checkpoint bytes changed during evaluation')
    rollout_graph_means = []
    rollout_graph_final = []
    rollout_graph_auc = []
    for position in range(120):
        n = int(batch.num_nodes[position].item())
        pred = autonomous.corrected_visited[position, :n, :n].bool()
        truth = target_visited[position, :n, :n].bool()
        if n:
            errors = (pred != truth).float().mean(dim=1)
            rollout_graph_means.append(as_float(errors.mean()))
            rollout_graph_final.append(as_float(errors[-1]))
            rollout_graph_auc.append(as_float(errors.sum() / n))
    rollout = {
        **autonomous_rollout,
        'graph_mean_hamming_error': float(np.mean(rollout_graph_means)) if rollout_graph_means else None,
        'graph_mean_final_hamming_error': float(np.mean(rollout_graph_final)) if rollout_graph_final else None,
        'graph_mean_error_auc': float(np.mean(rollout_graph_auc)) if rollout_graph_auc else None,
    }
    convergence_check = {
        'exact': convergence['exact'],
        'total': convergence['total'],
        'agreement': convergence['agreement'],
        'registered_primitive_exact': convergence_existing.exact,
        'registered_primitive_total': convergence_existing.total,
    }
    subgroups = build_subgroups(per_graph, arrays)
    failures = [row['graph_id'] for row in per_graph if not row['graph_exact']]
    oracle_raw_failures = [row['graph_id'] for row in per_graph if not row['oracle_raw_graph_exact']]
    oracle_corrected_failures = [row['graph_id'] for row in per_graph if not row['oracle_corrected_graph_exact']]
    local_but_autonomous_fail = [row['graph_id'] for row in per_graph if row['oracle_corrected_graph_exact'] and not row['graph_exact']]
    result = {
        'experiment': experiment,
        'seed': seed,
        'checkpoint': str(checkpoint_path.relative_to(ROOT)),
        'checkpoint_sha256': expected['sha256'],
        'checkpoint_step': checkpoint_step,
        'split': 'validation_iid',
        'graphs': int(canonical.graphs),
        'graph_ids_sha256': ids_hash,
        'authorization': str(authorization_path.relative_to(ROOT)),
        'authorization_sha256': authorization_sha,
        'definitions_sha256': definitions_sha,
        'protocol_sha256': PROTOCOL_SHA,
        'dataset_content_sha256': D1_CONTENT,
        'canonical_evaluation_result': canonical.as_dict(),
        'gates': {
            'G6': {
                'pass': bool(canonical.as_dict()['g6_criterion_met']),
                'metric_name': 'raw thresholded visited balanced accuracy under oracle_conditioned inputs',
                'value': float(canonical.g6_raw_balanced_accuracy),
                'threshold': 0.98,
                'both_classes_present': bool(canonical.g6_valid),
                'undefined': not bool(canonical.g6_valid),
            },
            'G7': {
                'pass': bool(canonical.as_dict()['g7_criterion_met']),
                'metric_name': 'monotonicity-corrected autonomous graph-exact first-reach accuracy',
                'graphs_exact': int(canonical.g7_graphs_exact),
                'denominator': int(canonical.graphs),
                'value': float(canonical.g7_graph_exact_first_reach),
                'threshold': 0.90,
                'required_exact_graphs': 108,
                'undefined': False,
            },
        },
        'visited_state': {
            'oracle_conditioned': {'raw': oracle_raw, 'corrected': oracle_corrected},
            'autonomous': {'raw': autonomous_raw, 'corrected': autonomous_corrected},
        },
        'frontier': {
            'oracle_conditioned': {'derived': oracle_frontier, 'auxiliary': oracle_aux_frontier},
            'autonomous': {'derived': autonomous_frontier, 'auxiliary': autonomous_aux_frontier},
        },
        'reach_errors': {
            'oracle_conditioned': {
                'premature': oracle_reach_errors.premature,
                'delayed': oracle_reach_errors.delayed,
                'missed': oracle_reach_errors.missed,
                'exact': oracle_reach_errors.exact,
                'reachable_nodes': oracle_reach_errors.reachable_nodes,
            },
            'autonomous': {
                'premature': autonomous_reach_errors.premature,
                'delayed': autonomous_reach_errors.delayed,
                'missed': autonomous_reach_errors.missed,
                'exact': autonomous_reach_errors.exact,
                'reachable_nodes': autonomous_reach_errors.reachable_nodes,
            },
        },
        'unreachable_false_positives': {
            'oracle_conditioned': oracle_unreachable,
            'autonomous': autonomous_unreachable,
        },
        'monotonicity_interventions': {
            'oracle_conditioned': oracle_interventions,
            'autonomous': autonomous_interventions,
        },
        'first_error_step': {
            'oracle_conditioned': first_error_summary(oracle_first_errors),
            'autonomous': first_error_summary(autonomous_first_errors),
        },
        'oracle_transition_error_with_latent_carryover': oracle_transition,
        'autonomous_rollout_error': rollout,
        'convergence_agreement': convergence_check,
        'evaluation_loss': {
            'weights': {'visited_positive_weight': VISITED_POSITIVE_WEIGHT, 'frontier_positive_weight': FRONTIER_POSITIVE_WEIGHT},
            'oracle_conditioned': {'total': as_float(oracle_loss.total), 'visited': as_float(oracle_loss.visited), 'frontier': as_float(oracle_loss.frontier)},
            'autonomous': {'total': as_float(autonomous_loss.total), 'visited': as_float(autonomous_loss.visited), 'frontier': as_float(autonomous_loss.frontier)},
            'gate': False,
        },
        'per_graph': per_graph,
        'subgroups': subgroups,
        'failure_analysis': {
            'autonomous_failed_graph_ids': failures,
            'autonomous_failed_count': len(failures),
            'oracle_raw_failed_graph_ids': oracle_raw_failures,
            'oracle_raw_failed_count': len(oracle_raw_failures),
            'oracle_corrected_failed_graph_ids': oracle_corrected_failures,
            'oracle_corrected_failed_count': len(oracle_corrected_failures),
            'oracle_corrected_exact_but_autonomous_failed_graph_ids': local_but_autonomous_fail,
            'oracle_corrected_exact_but_autonomous_failed_count': len(local_but_autonomous_fail),
            'graphs_with_oracle_raw_state_error': sum(int(row['oracle_raw_state_errors']) > 0 for row in per_graph),
            'graphs_with_autonomous_corrected_state_error': sum(int(row['corrected_state_errors']) > 0 for row in per_graph),
            'graphs_with_first_error_at_round_1': sum(row['first_error_step'] == 1 for row in per_graph),
            'graphs_without_autonomous_error': sum(bool(row['graph_exact']) for row in per_graph),
            'note': 'Descriptive only. Oracle-corrected exact but autonomous failure is consistent with rollout error accumulation; it is not a causal claim.',
        },
        'metadata': metadata,
        'execution': {
            'device': 'cpu',
            'precision': 'FP32',
            'torch_version': torch.__version__,
            'torch_intra_op_threads': torch.get_num_threads(),
            'torch_inter_op_threads': torch.get_num_interop_threads(),
            'cuda_visible_devices': str(__import__('os').environ.get('CUDA_VISIBLE_DEVICES')),
            'cuda_available': bool(torch.cuda.is_available()),
            'model_training_mode_before': bool(model_was_training),
            'model_training_mode_after': bool(model.training),
            'gradients': 'disabled (torch.no_grad); no parameter gradients retained',
            'optimizer_steps': 0,
            'parameter_state_sha256_before': before_parameter_digest,
            'parameter_state_sha256_after': after_parameter_digest,
            'optimizer_state_sha256_before': before_optimizer_digest,
            'optimizer_state_sha256_after': after_optimizer_digest,
            'checkpoint_sha256_after': sha256(checkpoint_path),
            'peak_observed_rss_bytes': int(monitor.finish()),
            'data_load_seconds': data_seconds,
            'forward_seconds': forward_seconds,
            'total_elapsed_seconds': time.perf_counter() - overall_start,
            'primary_checkpoint_graph_evaluations': 120,
            'optimizer_state_entries': len(optimizer_state),
            'optimizer_step_values': optimizer_steps,
        },
    }
    output_path.write_bytes((json.dumps(clean(result), indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))
    early_array_path.unlink(missing_ok=True)
    early_partial_path.unlink(missing_ok=True)
    print(json.dumps({
        'output': str(output_path),
        'arrays': str(array_path),
        'seed': seed,
        'G6': result['gates']['G6'],
        'G7': result['gates']['G7'],
        'elapsed_seconds': result['execution']['total_elapsed_seconds'],
        'peak_rss_bytes': result['execution']['peak_observed_rss_bytes'],
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())