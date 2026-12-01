#!/usr/bin/env python
"""Post-training, training-view-only analysis for Phase 1A recovery runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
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
    unreachable_false_positive_rate,
)
from models.bfs_mpnn_gru import BFSMPNNGru, count_trainable_parameters
from training.losses import bfs_loss, compute_positive_weights
from training.phase1a import Phase1ADataset, make_graph_batch, validate_training_authorization


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if math.isnan(number) or math.isinf(number) else number
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def classification_metrics(metrics) -> dict:
    return {
        'balanced_accuracy': clean(metrics.balanced_accuracy),
        'true_positive_rate': clean(metrics.true_positive_rate),
        'true_negative_rate': clean(metrics.true_negative_rate),
        'true_positive': metrics.true_positive,
        'true_negative': metrics.true_negative,
        'false_positive': metrics.false_positive,
        'false_negative': metrics.false_negative,
        'valid': bool(metrics.valid),
    }


def frontier_summary(metrics) -> dict:
    return {
        'precision': clean(metrics.precision),
        'recall': clean(metrics.recall),
        'f1': clean(metrics.f1),
        'true_positive': metrics.true_positive,
        'false_positive': metrics.false_positive,
        'false_negative': metrics.false_negative,
        'valid': bool(metrics.valid),
    }


def reach_summary(metrics) -> dict:
    return {
        'premature': metrics.premature,
        'delayed': metrics.delayed,
        'missed': metrics.missed,
        'exact': metrics.exact,
        'reachable_nodes': metrics.reachable_nodes,
    }


def convergence_summary(metrics) -> dict:
    return {
        'exact': metrics.exact,
        'total': metrics.total,
        'agreement': clean(metrics.agreement),
    }


def graph_exact_summary(predicted: torch.Tensor, target: torch.Tensor, node_mask: torch.Tensor) -> dict:
    exact = int(graph_exact_first_reach(predicted, target, node_mask).sum().item())
    total = int(predicted.size(0))
    return {'exact': exact, 'total': total, 'rate': clean(exact / total if total else float('nan'))}


def first_error_summary(values: torch.Tensor) -> dict:
    observed = [int(value) for value in values.tolist() if int(value) >= 0]
    total = int(values.numel())
    if not observed:
        return {'graphs_with_error': 0, 'graphs_without_error': total, 'minimum_step': None, 'median_step': None, 'maximum_step': None}
    observed_sorted = sorted(observed)
    middle = len(observed_sorted) // 2
    if len(observed_sorted) % 2:
        median = float(observed_sorted[middle])
    else:
        median = (observed_sorted[middle - 1] + observed_sorted[middle]) / 2.0
    return {
        'graphs_with_error': len(observed),
        'graphs_without_error': total - len(observed),
        'minimum_step': observed_sorted[0],
        'median_step': clean(median),
        'maximum_step': observed_sorted[-1],
    }


def unreachable_summary(corrected: torch.Tensor, reachable: torch.Tensor, node_mask: torch.Tensor) -> dict:
    ever = corrected.any(dim=1)
    unreachable = node_mask & ~reachable
    total = int(unreachable.sum().item())
    false_positives = int((ever & unreachable).sum().item())
    return {
        'unreachable_nodes': total,
        'false_positives': false_positives,
        'rate': clean(false_positives / total if total else float('nan')),
    }


def state_error_summary(raw: torch.Tensor, corrected: torch.Tensor, target: torch.Tensor, node_mask: torch.Tensor, time_mask: torch.Tensor) -> dict:
    valid = node_mask.unsqueeze(1) & time_mask.unsqueeze(-1)
    return {
        'raw': int(((raw.bool() != target.bool()) & valid).sum().item()),
        'corrected': int(((corrected.bool() != target.bool()) & valid).sum().item()),
    }


def first_error_round(value: torch.Tensor) -> int | None:
    number = int(value.item())
    return number if number >= 0 else None


def role_metrics(role: str, indices: np.ndarray, batch, oracle, autonomous, dataset, losses: dict) -> tuple[dict, dict]:
    node_mask = batch.node_mask
    time_mask = batch.time_mask[:, 1:]
    target_visited = batch.visited[:, 1:, :]
    target_frontier = batch.frontier[:, 1:, :]
    valid = node_mask.unsqueeze(1) & time_mask.unsqueeze(-1)
    num_nodes = batch.num_nodes
    initial = autonomous.initial_visited

    raw_first = first_reach_from_rollout(initial, oracle.raw_visited, num_nodes)
    predicted_first = first_reach_from_rollout(initial, autonomous.corrected_visited, num_nodes)
    oracle_first = first_reach_from_rollout(initial, oracle.corrected_visited, num_nodes)
    autonomous_first_error = first_error_step(autonomous.corrected_visited, target_visited, node_mask, time_mask)
    oracle_first_error = first_error_step(oracle.corrected_visited, target_visited, node_mask, time_mask)

    oracle_interventions = monotonicity_intervention_metrics(oracle.monotonicity_interventions, node_mask, time_mask)
    autonomous_interventions = monotonicity_intervention_metrics(autonomous.monotonicity_interventions, node_mask, time_mask)

    split = {
        'role': role,
        'graphs': int(len(indices)),
        'node_rounds': int(valid.sum().item()),
        'selected_checkpoint_loss': {key: clean(value) for key, value in losses.items()},
        'oracle_raw_balanced_visited_accuracy': classification_metrics(balanced_visited_accuracy(oracle.raw_visited, target_visited, node_mask, time_mask)),
        'oracle_corrected_balanced_visited_accuracy': classification_metrics(balanced_visited_accuracy(oracle.corrected_visited, target_visited, node_mask, time_mask)),
        'autonomous_raw_balanced_visited_accuracy': classification_metrics(balanced_visited_accuracy(autonomous.raw_visited, target_visited, node_mask, time_mask)),
        'autonomous_corrected_balanced_visited_accuracy': classification_metrics(balanced_visited_accuracy(autonomous.corrected_visited, target_visited, node_mask, time_mask)),
        'oracle_derived_frontier': frontier_summary(frontier_metrics(oracle.derived_frontier, target_frontier, node_mask, time_mask)),
        'autonomous_derived_frontier': frontier_summary(frontier_metrics(autonomous.derived_frontier, target_frontier, node_mask, time_mask)),
        'oracle_auxiliary_frontier': frontier_summary(frontier_metrics(oracle.aux_frontier_pred, target_frontier, node_mask, time_mask)),
        'autonomous_auxiliary_frontier': frontier_summary(frontier_metrics(autonomous.aux_frontier_pred, target_frontier, node_mask, time_mask)),
        'oracle_reach_errors': reach_summary(reach_error_metrics(oracle_first, batch.first_reach, batch.reachable, node_mask)),
        'autonomous_reach_errors': reach_summary(reach_error_metrics(predicted_first, batch.first_reach, batch.reachable, node_mask)),
        'oracle_graph_exact_first_reach': graph_exact_summary(oracle_first, batch.first_reach, node_mask),
        'raw_graph_exact_first_reach': graph_exact_summary(raw_first, batch.first_reach, node_mask),
        'graph_exact_first_reach': graph_exact_summary(predicted_first, batch.first_reach, node_mask),
        'oracle_first_error_step': first_error_summary(oracle_first_error),
        'first_error_step': first_error_summary(autonomous_first_error),
        'oracle_convergence_agreement': convergence_summary(predicted_convergence_agreement(oracle.derived_frontier, batch.convergence_step, time_mask)),
        'convergence_agreement': convergence_summary(predicted_convergence_agreement(autonomous.derived_frontier, batch.convergence_step, time_mask)),
        'oracle_state_errors': state_error_summary(oracle.raw_visited, oracle.corrected_visited, target_visited, node_mask, time_mask),
        'autonomous_state_errors': state_error_summary(autonomous.raw_visited, autonomous.corrected_visited, target_visited, node_mask, time_mask),
        'oracle_unreachable': unreachable_summary(oracle.corrected_visited, batch.reachable, node_mask),
        'unreachable': unreachable_summary(autonomous.corrected_visited, batch.reachable, node_mask),
        'monotonicity_interventions': {'oracle': {key: clean(value) for key, value in oracle_interventions.items()}, 'autonomous': {key: clean(value) for key, value in autonomous_interventions.items()}},
    }

    per_graph = []
    for position, dataset_index in enumerate(indices):
        n = int(num_nodes[position].item())
        nm = node_mask[position:position + 1, :n]
        tm = time_mask[position:position + 1, :]
        tgt = target_visited[position:position + 1, :, :n]
        tgt_frontier = target_frontier[position:position + 1, :, :n]
        raw = oracle.raw_visited[position:position + 1, :, :n]
        corr = oracle.corrected_visited[position:position + 1, :, :n]
        deriv = oracle.derived_frontier[position:position + 1, :, :n]
        aux = oracle.aux_frontier_pred[position:position + 1, :, :n]
        a_raw = autonomous.raw_visited[position:position + 1, :, :n]
        a_corr = autonomous.corrected_visited[position:position + 1, :, :n]
        a_deriv = autonomous.derived_frontier[position:position + 1, :, :n]
        a_aux = autonomous.aux_frontier_pred[position:position + 1, :, :n]
        a_int = autonomous.monotonicity_interventions[position:position + 1, :, :n]
        o_int = oracle.monotonicity_interventions[position:position + 1, :, :n]
        raw_first_graph = first_reach_from_rollout(initial[position:position + 1, :n], raw, num_nodes[position:position + 1])
        pred_first_graph = first_reach_from_rollout(initial[position:position + 1, :n], a_corr, num_nodes[position:position + 1])
        oracle_first_graph = first_reach_from_rollout(initial[position:position + 1, :n], corr, num_nodes[position:position + 1])
        target_first_graph = batch.first_reach[position:position + 1, :n]
        reachable_graph = batch.reachable[position:position + 1, :n]
        unreachable_nodes = (~reachable_graph[0] & nm[0]).nonzero(as_tuple=False).flatten().tolist()
        ever_auto = a_corr.any(dim=1)
        ever_oracle = corr.any(dim=1)
        auto_unreachable_fp = [int(item) for item in ((ever_auto & ~reachable_graph) & nm)[0].nonzero(as_tuple=False).flatten().tolist()]
        oracle_unreachable_fp = [int(item) for item in ((ever_oracle & ~reachable_graph) & nm)[0].nonzero(as_tuple=False).flatten().tolist()]
        auto_raw_errors = int(((a_raw.bool() != tgt.bool()) & nm.unsqueeze(1) & tm.unsqueeze(-1)).sum().item())
        auto_corr_errors = int(((a_corr.bool() != tgt.bool()) & nm.unsqueeze(1) & tm.unsqueeze(-1)).sum().item())
        oracle_raw_errors = int(((raw.bool() != tgt.bool()) & nm.unsqueeze(1) & tm.unsqueeze(-1)).sum().item())
        oracle_corr_errors = int(((corr.bool() != tgt.bool()) & nm.unsqueeze(1) & tm.unsqueeze(-1)).sum().item())
        auto_raw_first_error = first_error_step(a_raw, tgt, nm, tm)
        auto_corr_first_error = first_error_step(a_corr, tgt, nm, tm)
        oracle_raw_first_error = first_error_step(raw, tgt, nm, tm)
        oracle_corr_first_error = first_error_step(corr, tgt, nm, tm)
        exact = bool(graph_exact_first_reach(pred_first_graph, target_first_graph, nm).item())
        oracle_exact = bool(graph_exact_first_reach(oracle_first_graph, target_first_graph, nm).item())
        raw_exact = bool(graph_exact_first_reach(raw_first_graph, target_first_graph, nm).item())
        reach = reach_error_metrics(pred_first_graph, target_first_graph, reachable_graph, nm)
        mismatch_nodes = [int(item) for item in ((pred_first_graph != target_first_graph) & nm)[0].nonzero(as_tuple=False).flatten().tolist()]
        auto_class = classification_metrics(balanced_visited_accuracy(a_corr, tgt, nm, tm))
        oracle_class = classification_metrics(balanced_visited_accuracy(corr, tgt, nm, tm))
        auto_frontier = frontier_summary(frontier_metrics(a_deriv, tgt_frontier, nm, tm))
        auto_aux = frontier_summary(frontier_metrics(a_aux, tgt_frontier, nm, tm))
        auto_conv = convergence_summary(predicted_convergence_agreement(a_deriv, batch.convergence_step[position:position + 1], tm))
        if exact:
            failure = 'exact'
        elif reach.premature and reach.delayed:
            failure = 'mixed_premature_delayed'
        elif reach.premature:
            failure = 'premature'
        elif reach.delayed:
            failure = 'delayed'
        elif reach.missed:
            failure = 'missed'
        else:
            failure = 'other'
        per_graph.append({
            'role': role,
            'graph_id': str(dataset.inputs['graph_id'][dataset_index]),
            'family': str(dataset.inputs['family'][dataset_index]),
            'source': int(batch.source[position].item()),
            'nodes': n,
            'reachable_nodes': int(reachable_graph.sum().item()),
            'unreachable_nodes': len(unreachable_nodes),
            'bfs_depth': int(target_first_graph[target_first_graph >= 0].max().item()) if bool((target_first_graph >= 0).any()) else 0,
            'true_convergence_round': int(batch.convergence_step[position].item()),
            'graph_exact': exact,
            'oracle_graph_exact': oracle_exact,
            'raw_graph_exact': raw_exact,
            'failure': failure,
            'autonomous': {'classification': auto_class, 'derived_frontier': auto_frontier, 'auxiliary_frontier': auto_aux, 'convergence_agreement': auto_conv, 'reach_errors': reach_summary(reach)},
            'oracle': {'classification': oracle_class},
            'execution': {
                'oracle': {'raw_state_errors': oracle_raw_errors, 'corrected_state_errors': oracle_corr_errors, 'first_raw_error_round': first_error_round(oracle_raw_first_error), 'first_corrected_error_round': first_error_round(oracle_corr_first_error), 'monotonicity_interventions': int(o_int.sum().item()), 'unreachable_false_positive_nodes': oracle_unreachable_fp},
                'autonomous': {'raw_state_errors': auto_raw_errors, 'corrected_state_errors': auto_corr_errors, 'first_raw_error_round': first_error_round(auto_raw_first_error), 'first_corrected_error_round': first_error_round(auto_corr_first_error), 'monotonicity_interventions': int(a_int.sum().item()), 'unreachable_false_positive_nodes': auto_unreachable_fp},
            },
            'predicted_first_reach': pred_first_graph[0].tolist(),
            'raw_predicted_first_reach': raw_first_graph[0].tolist(),
            'oracle_predicted_first_reach': oracle_first_graph[0].tolist(),
            'true_first_reach': target_first_graph[0].tolist(),
            'first_reach_mismatch_nodes': mismatch_nodes,
        })

    arrays = {
        role + '_node_mask': node_mask.cpu().numpy(),
        role + '_time_mask': time_mask.cpu().numpy(),
        role + '_target_visited': target_visited.cpu().numpy(),
        role + '_target_frontier': target_frontier.cpu().numpy(),
        role + '_target_first_reach': batch.first_reach.cpu().numpy(),
        role + '_reachable': batch.reachable.cpu().numpy(),
        role + '_convergence_step': batch.convergence_step.cpu().numpy(),
        role + '_pred_first_reach': predicted_first.cpu().numpy(),
        role + '_raw_first_reach': raw_first.cpu().numpy(),
        role + '_oracle_first_reach': oracle_first.cpu().numpy(),
        role + '_first_error': autonomous_first_error.cpu().numpy(),
        role + '_oracle_first_error': oracle_first_error.cpu().numpy(),
        role + '_initial_visited': initial.cpu().numpy(),
        role + '_oracle_raw': oracle.raw_visited.cpu().numpy(),
        role + '_oracle_corrected': oracle.corrected_visited.cpu().numpy(),
        role + '_oracle_derived': oracle.derived_frontier.cpu().numpy(),
        role + '_oracle_aux': oracle.aux_frontier_pred.cpu().numpy(),
        role + '_oracle_interventions': oracle.monotonicity_interventions.cpu().numpy(),
        role + '_oracle_raw_logits': oracle.raw_logits.cpu().numpy(),
        role + '_oracle_aux_logits': oracle.aux_frontier_logits.cpu().numpy(),
        role + '_autonomous_raw': autonomous.raw_visited.cpu().numpy(),
        role + '_autonomous_corrected': autonomous.corrected_visited.cpu().numpy(),
        role + '_autonomous_derived': autonomous.derived_frontier.cpu().numpy(),
        role + '_autonomous_aux': autonomous.aux_frontier_pred.cpu().numpy(),
        role + '_autonomous_interventions': autonomous.monotonicity_interventions.cpu().numpy(),
        role + '_autonomous_raw_logits': autonomous.raw_logits.cpu().numpy(),
        role + '_autonomous_aux_logits': autonomous.aux_frontier_logits.cpu().numpy(),
        role + '_graph_id': np.asarray([str(dataset.inputs['graph_id'][index]) for index in indices]),
        role + '_num_nodes': num_nodes.cpu().numpy(),
    }
    return split, {'per_graph': per_graph, 'arrays': arrays}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--authorization', required=True)
    parser.add_argument('--seed', required=True, type=int)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(8)
    run_dir = (ROOT / args.run_dir).resolve()
    auth_path = (ROOT / args.authorization).resolve()
    protocol_path = ROOT / 'configs/phase1a/proposed_protocol_v0.5.0.json'
    checkpoint_path = run_dir / 'checkpoint.pt'
    output_path = run_dir / 'analysis.json'
    array_path = run_dir / 'per_graph_arrays.npz'
    if output_path.exists() or array_path.exists():
        raise FileExistsError('analysis output already exists')
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    protocol_sha256 = sha256(protocol_path)
    authorization = json.loads(auth_path.read_text(encoding='utf-8'))
    validate_training_authorization(protocol, protocol_sha256, authorization, stage='main', seed=args.seed)
    dataset = Phase1ADataset.load_training_view(ROOT / 'data/phase1a/v0.4.1-d1-train-view', protocol=protocol, protocol_sha256=protocol_sha256, authorization=authorization, seed=args.seed)
    dataset.validate_no_ood()
    if int((dataset.inputs['split'] == 'train').sum()) != 240:
        raise RuntimeError('training view does not contain exactly 240 authorized graphs')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint['protocol_sha256'] != protocol_sha256:
        raise RuntimeError('checkpoint protocol hash mismatch')
    if checkpoint['stage'] != 'main' or int(checkpoint['seed']) != args.seed or int(checkpoint['step']) != 2500:
        raise RuntimeError('checkpoint is not the expected seed-2500 main checkpoint')
    if checkpoint['dataset_manifest_sha256'] != authorization['dataset_manifest_sha256']:
        raise RuntimeError('checkpoint parent dataset hash mismatch')
    if checkpoint['training_view_content_sha256'] != authorization['training_view_content_sha256'] or checkpoint['training_view_manifest_sha256'] != authorization['training_view_manifest_sha256']:
        raise RuntimeError('checkpoint training-view identity mismatch')
    optimizer = checkpoint.get('optimizer', {})
    optimizer_state = optimizer.get('state', {}) if isinstance(optimizer, dict) else {}
    optimizer_steps = sorted({int(value['step'].item()) for value in optimizer_state.values() if 'step' in value})
    model = BFSMPNNGru()
    parameter_count = count_trainable_parameters(model)
    if parameter_count != 42498:
        raise RuntimeError('parameter count is not 42498')
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    optimization_indices = dataset.indices('train', role='optimization')
    internal_tune_indices = dataset.indices('train', role='internal_tune')
    if len(optimization_indices) != 192 or len(internal_tune_indices) != 48:
        raise RuntimeError('training roles do not match 192/48')
    optimization_batch = make_graph_batch(dataset, optimization_indices, device=torch.device('cpu'))
    internal_tune_batch = make_graph_batch(dataset, internal_tune_indices, device=torch.device('cpu'))
    visited_weight, frontier_weight = compute_positive_weights(
        torch.as_tensor(optimization_batch.visited[:, 1:, :], dtype=torch.bool),
        torch.as_tensor(optimization_batch.frontier[:, 1:, :], dtype=torch.bool),
        optimization_batch.node_mask,
        optimization_batch.time_mask[:, 1:],
    )
    all_arrays = {}
    splits = {}
    per_graph = {}
    with torch.no_grad():
        for role, batch, indices in (('optimization', optimization_batch, optimization_indices), ('internal_tune', internal_tune_batch, internal_tune_indices)):
            steps = int(batch.visited.size(1) - 1)
            oracle = model(edge_index=batch.edge_index, edge_batch=batch.edge_batch, node_mask=batch.node_mask, source=batch.source, mode='oracle_conditioned', visited_sequence=batch.visited[:, :-1, :], frontier_sequence=batch.frontier[:, :-1, :])
            autonomous = model(edge_index=batch.edge_index, edge_batch=batch.edge_batch, node_mask=batch.node_mask, source=batch.source, mode='autonomous', steps=steps)
            loss = bfs_loss(oracle, batch.visited, batch.frontier, batch.node_mask, batch.time_mask, visited_positive_weight=visited_weight, frontier_positive_weight=frontier_weight)
            loss_dict = {'total': loss.total.item(), 'visited': loss.visited.item(), 'frontier': loss.frontier.item(), 'visited_positive_weight': loss.visited_positive_weight, 'frontier_positive_weight': loss.frontier_positive_weight}
            split, graph_data = role_metrics(role, indices, batch, oracle, autonomous, dataset, loss_dict)
            splits[role] = split
            per_graph[role] = graph_data['per_graph']
            all_arrays.update(graph_data['arrays'])
    elapsed = time.perf_counter() - started
    payload = {
        'scope': 'CPU FP32 post-training inference on the D1 optimization and internal-tune roles only; no held-out targets, no optimizer steps',
        'horizon': 'Model runs to batch max nodes; metrics mask each graph after its own node count',
        'protocol_sha256': protocol_sha256,
        'checkpoint_sha256': sha256(checkpoint_path),
        'checkpoint_step': int(checkpoint['step']),
        'authorization_sha256': sha256(auth_path),
        'parent_content_sha256': authorization['dataset_manifest_sha256'],
        'view_content_sha256': authorization['training_view_content_sha256'],
        'view_manifest_sha256': authorization['training_view_manifest_sha256'],
        'parameter_count': parameter_count,
        'optimizer_state_entries': len(optimizer_state),
        'optimizer_step_values': optimizer_steps,
        'optimizer_steps_performed': 0,
        'analysis_threads': int(torch.get_num_threads()),
        'analysis_elapsed_seconds': clean(elapsed),
        'artifact_reads_from_data': ['data/phase1a/v0.4.1-d1-train-view/inputs.npz', 'data/phase1a/v0.4.1-d1-train-view/targets.npz', 'data/phase1a/v0.4.1-d1-train-view/manifest.json'],
        'past_training_canonical_target_access': 'Post-training only; no optimizer step and no historical run log access.',
        'undefined_metrics': 'null if balanced classification lacks a class, an error set is empty, or a denominator is zero',
        'splits': splits,
        'per_graph': per_graph,
    }
    output_path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    np.savez_compressed(array_path, **all_arrays)
    print(json.dumps({'analysis': str(output_path), 'arrays': str(array_path), 'elapsed_seconds': clean(elapsed), 'checkpoint_step': int(checkpoint['step'])}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
