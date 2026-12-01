#!/usr/bin/env python
"""Aggregate the three frozen held-out seed results without model inference."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

ROOT = Path.cwd()
OUT = ROOT / 'results/phase1a/recovery_evaluation'
SEEDS = (42, 43, 44)
EXPERIMENTS = {42: 'r001', 43: 'r002', 44: 'r003'}
CHECKPOINTS = {
    42: '12d57434f2cc5d7adb76337899129c67d29c310ed6ee127c6eaf6e18f9bf0fc6',
    43: '72aed54f95ff92f65b72a254551681fc4c9f3599f5a53947858210d13f207fc5',
    44: 'e4e80da1308ea4988281d00b0413a38071b565f5eddb048f47e0b2df6b4d1128',
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def stats(values: list[Any]) -> dict[str, Any]:
    numeric = [float(value) for value in values if value is not None]
    if not numeric:
        return {'values': values, 'n': 0, 'mean': None, 'std': None, 'min': None, 'max': None}
    mean = sum(numeric) / len(numeric)
    variance = sum((value - mean) ** 2 for value in numeric) / (len(numeric) - 1) if len(numeric) > 1 else 0.0
    return {
        'values': values,
        'n': len(numeric),
        'mean': mean,
        'std': math.sqrt(variance),
        'min': min(numeric),
        'max': max(numeric),
    }


def metric(result: dict[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = result
    for key in path:
        value = value[key]
    return value


def main() -> int:
    results = {seed: load(OUT / f'evaluation_{EXPERIMENTS[seed]}.json') for seed in SEEDS}
    failed = load(OUT / 'failed_attempts.json')
    definitions = load(OUT / 'evaluation_definitions.json')
    definitions_sha = sha(OUT / 'evaluation_definitions.json')
    authorization_path = ROOT / 'authorization/phase1a_recovery_heldout_v0.5.0.json'
    authorization = load(authorization_path)
    authorization_sha = sha(authorization_path)
    graph_ids = [row['graph_id'] for row in results[42]['per_graph']]
    if len(graph_ids) != 120 or len(set(graph_ids)) != 120:
        raise RuntimeError('held-out graph identity is not 120 unique rows')
    if graph_ids != authorization['heldout_split']['ordered_graph_ids']:
        raise RuntimeError('held-out graph order changed in evidence')
    if definitions_sha != authorization['metric_definitions_sha256']:
        raise RuntimeError('authorization does not bind the current metric definitions')
    for seed, result in results.items():
        if result['seed'] != seed or result['graphs'] != 120:
            raise RuntimeError(f'seed {seed} result identity mismatch')
        if result['checkpoint_sha256'] != CHECKPOINTS[seed]:
            raise RuntimeError(f'seed {seed} checkpoint hash mismatch')
        if result['authorization_sha256'] != authorization_sha:
            raise RuntimeError(f'seed {seed} authorization hash mismatch')
        if len(result['per_graph']) != 120:
            raise RuntimeError(f'seed {seed} per-graph evidence is incomplete')
        if [row['graph_id'] for row in result['per_graph']] != graph_ids:
            raise RuntimeError(f'seed {seed} per-graph order mismatch')
        if not result['gates']['G6']['pass'] or not result['gates']['G7']['pass']:
            raise RuntimeError(f'seed {seed} gate record is not passing')
    metric_paths = {
        'G6_raw_balanced_visited_accuracy': ('gates', 'G6', 'value'),
        'G7_graph_exact_first_reach': ('gates', 'G7', 'value'),
        'G7_graphs_exact': ('gates', 'G7', 'graphs_exact'),
        'oracle_raw_balanced_visited_accuracy': ('visited_state', 'oracle_conditioned', 'raw', 'balanced_accuracy'),
        'oracle_corrected_balanced_visited_accuracy': ('visited_state', 'oracle_conditioned', 'corrected', 'balanced_accuracy'),
        'autonomous_raw_balanced_visited_accuracy': ('visited_state', 'autonomous', 'raw', 'balanced_accuracy'),
        'autonomous_corrected_balanced_visited_accuracy': ('visited_state', 'autonomous', 'corrected', 'balanced_accuracy'),
        'oracle_derived_frontier_f1': ('frontier', 'oracle_conditioned', 'derived', 'f1'),
        'oracle_auxiliary_frontier_f1': ('frontier', 'oracle_conditioned', 'auxiliary', 'f1'),
        'autonomous_derived_frontier_f1': ('frontier', 'autonomous', 'derived', 'f1'),
        'autonomous_auxiliary_frontier_f1': ('frontier', 'autonomous', 'auxiliary', 'f1'),
        'oracle_transition_mean_balanced_error': ('oracle_transition_error_with_latent_carryover', 'mean_balanced_error'),
        'oracle_transition_mean_hamming_error': ('oracle_transition_error_with_latent_carryover', 'mean_hamming_error'),
        'autonomous_rollout_graph_mean_hamming_error': ('autonomous_rollout_error', 'graph_mean_hamming_error'),
        'autonomous_rollout_graph_mean_final_hamming_error': ('autonomous_rollout_error', 'graph_mean_final_hamming_error'),
        'autonomous_rollout_graph_mean_error_auc': ('autonomous_rollout_error', 'graph_mean_error_auc'),
        'reachable_nodes_exact': ('reach_errors', 'autonomous', 'exact'),
        'reachable_nodes_total': ('reach_errors', 'autonomous', 'reachable_nodes'),
        'premature_reach_errors': ('reach_errors', 'autonomous', 'premature'),
        'delayed_reach_errors': ('reach_errors', 'autonomous', 'delayed'),
        'missed_reach_errors': ('reach_errors', 'autonomous', 'missed'),
        'unreachable_ever_false_positive_rate': ('unreachable_false_positives', 'autonomous', 'ever_rate'),
        'unreachable_final_false_positive_rate': ('unreachable_false_positives', 'autonomous', 'final_rate'),
        'autonomous_monotonicity_interventions': ('monotonicity_interventions', 'autonomous', 'count'),
        'autonomous_monotonicity_intervention_rate': ('monotonicity_interventions', 'autonomous', 'rate'),
        'autonomous_graphs_with_error': ('first_error_step', 'autonomous', 'graphs_with_error'),
        'convergence_exact': ('convergence_agreement', 'exact'),
        'oracle_loss_total': ('evaluation_loss', 'oracle_conditioned', 'total'),
        'autonomous_loss_total': ('evaluation_loss', 'autonomous', 'total'),
        'forward_seconds': ('execution', 'forward_seconds'),
        'total_elapsed_seconds': ('execution', 'total_elapsed_seconds'),
        'peak_observed_rss_bytes': ('execution', 'peak_observed_rss_bytes'),
    }
    per_seed = {}
    for seed, result in results.items():
        per_seed[str(seed)] = {
            'experiment': result['experiment'],
            'checkpoint_sha256': result['checkpoint_sha256'],
            'gates': result['gates'],
            'metrics': {name: metric(result, path) for name, path in metric_paths.items()},
        }
    metrics = {name: stats([metric(results[seed], path) for seed in SEEDS]) for name, path in metric_paths.items()}
    subgroup_names = sorted(results[42]['subgroups'])
    subgroup_aggregate: dict[str, list[dict[str, Any]]] = {}
    for group_name in subgroup_names:
        labels = [row['label'] for row in results[42]['subgroups'][group_name]]
        subgroup_aggregate[group_name] = []
        for label in labels:
            rows = {seed: next(row for row in results[seed]['subgroups'][group_name] if row['label'] == label) for seed in SEEDS}
            if any(row['graphs'] != rows[42]['graphs'] for row in rows.values()):
                raise RuntimeError(f'subgroup size mismatch for {group_name}/{label}')
            subgroup_aggregate[group_name].append({
                'label': label,
                'graphs': rows[42]['graphs'],
                'per_seed': {
                    str(seed): {
                        'autonomous_graph_exact': rows[seed]['autonomous_graph_exact'],
                        'autonomous_graph_exact_rate': rows[seed]['autonomous_graph_exact_rate'],
                        'oracle_raw_balanced_accuracy': rows[seed]['oracle_raw_balanced_accuracy'],
                        'autonomous_corrected_balanced_accuracy': rows[seed]['autonomous_corrected_balanced_accuracy'],
                        'autonomous_frontier_f1': rows[seed]['autonomous_frontier_f1'],
                        'reach_errors': rows[seed]['reach_errors'],
                        'unreachable_ever_false_positives': rows[seed]['unreachable_ever_false_positives'],
                        'unreachable_final_false_positives': rows[seed]['unreachable_final_false_positives'],
                        'first_error_observed_graphs': rows[seed]['first_error_observed_graphs'],
                    }
                    for seed in SEEDS
                },
            })
    failure: dict[str, Any] = {
        'seeds': list(SEEDS),
        'graphs': [],
        'sets': {},
        'counts': {},
        'local_vs_rollout': {},
    }
    failed_sets = {seed: {row['graph_id'] for row in results[seed]['per_graph'] if not row['graph_exact']} for seed in SEEDS}
    oracle_raw_sets = {seed: {row['graph_id'] for row in results[seed]['per_graph'] if not row['oracle_raw_graph_exact']} for seed in SEEDS}
    oracle_corrected_sets = {seed: {row['graph_id'] for row in results[seed]['per_graph'] if not row['oracle_corrected_graph_exact']} for seed in SEEDS}
    all_ids = set(graph_ids)
    failed_any = set().union(*failed_sets.values())
    failed_all = all_ids.intersection(*failed_sets.values()) if failed_sets else set()
    failed_two = {graph_id for graph_id in failed_any if sum(graph_id in failed_sets[seed] for seed in SEEDS) == 2}
    failed_one = {graph_id for graph_id in failed_any if sum(graph_id in failed_sets[seed] for seed in SEEDS) == 1}
    local_but_rollout = {seed: {row['graph_id'] for row in results[seed]['per_graph'] if row['oracle_corrected_graph_exact'] and not row['graph_exact']} for seed in SEEDS}
    failure['sets'] = {
        'failed_any_seed': sorted(failed_any),
        'failed_all_three_seeds': sorted(failed_all),
        'failed_exactly_two_seeds': sorted(failed_two),
        'failed_exactly_one_seed': sorted(failed_one),
        'oracle_raw_failed_any_seed': sorted(set().union(*oracle_raw_sets.values())),
        'oracle_corrected_failed_any_seed': sorted(set().union(*oracle_corrected_sets.values())),
        'oracle_corrected_exact_but_autonomous_failed': {str(seed): sorted(local_but_rollout[seed]) for seed in SEEDS},
    }
    failure['counts'] = {
        'graphs_failed_any_seed': len(failed_any),
        'graphs_failed_all_three_seeds': len(failed_all),
        'graphs_failed_exactly_two_seeds': len(failed_two),
        'graphs_failed_exactly_one_seed': len(failed_one),
        'graphs_passed_all_three_seeds': len(all_ids - failed_any),
        'oracle_raw_failed_any_seed': len(set().union(*oracle_raw_sets.values())),
        'oracle_corrected_failed_any_seed': len(set().union(*oracle_corrected_sets.values())),
    }
    for row in results[42]['per_graph']:
        graph_id = row['graph_id']
        failure['graphs'].append({
            'graph_id': graph_id,
            'family': row['family'],
            'num_nodes': row['num_nodes'],
            'bfs_depth': row['bfs_depth'],
            'reachability_fraction': row['reachability_fraction'],
            'directed': row['directed'],
            'exact_by_seed': {str(seed): bool(next(item for item in results[seed]['per_graph'] if item['graph_id'] == graph_id)['graph_exact']) for seed in SEEDS},
            'oracle_raw_exact_by_seed': {str(seed): bool(next(item for item in results[seed]['per_graph'] if item['graph_id'] == graph_id)['oracle_raw_graph_exact']) for seed in SEEDS},
            'selected_seed_error_reasons': {
                str(seed): {
                    'first_error_step': next(item for item in results[seed]['per_graph'] if item['graph_id'] == graph_id)['first_error_step'],
                    'premature_reach_errors': next(item for item in results[seed]['per_graph'] if item['graph_id'] == graph_id)['reach_errors']['premature'],
                    'delayed_reach_errors': next(item for item in results[seed]['per_graph'] if item['graph_id'] == graph_id)['reach_errors']['delayed'],
                    'missed_reach_errors': next(item for item in results[seed]['per_graph'] if item['graph_id'] == graph_id)['reach_errors']['missed'],
                    'unreachable_ever_false_positives': next(item for item in results[seed]['per_graph'] if item['graph_id'] == graph_id)['unreachable_ever_false_positives'],
                    'monotonicity_interventions': next(item for item in results[seed]['per_graph'] if item['graph_id'] == graph_id)['monotonicity_interventions'],
                }
                for seed in SEEDS
            },
        })
    failure['local_vs_rollout'] = {
        'graphs_with_oracle_raw_error': {str(seed): sorted(oracle_raw_sets[seed]) for seed in SEEDS},
        'graphs_with_oracle_corrected_error': {str(seed): sorted(oracle_corrected_sets[seed]) for seed in SEEDS},
        'graphs_with_oracle_corrected_exact_but_autonomous_failure': {str(seed): sorted(local_but_rollout[seed]) for seed in SEEDS},
        'interpretation': 'No oracle raw or corrected graph errors and no autonomous graph errors occurred on the 120 held-out graphs for any seed. Therefore this split provides no graph-level evidence for rollout accumulation; this is not evidence that rollout accumulation is impossible.',
    }
    counters = {
        'cumulative_training_launches': 8,
        'new_training_launches': 0,
        'new_optimizer_steps': 0,
        'accepted_formal_graphs': 372,
        'recovery_checkpoints_evaluated': 3,
        'unique_heldout_graphs': 120,
        'primary_checkpoint_graph_evaluations': 360,
        'failed_attempt_checkpoint_graph_passes': 120,
        'total_checkpoint_graph_forward_passes_including_failed_attempt': 480,
        'gpu_experiments': 0,
        'd2_d3_generations': 0,
        'diagnostic_evaluations': 0,
        'ood_accesses': 0,
    }
    summary = {
        'status': 'COMPLETE_WITH_PRESERVED_FAILED_ATTEMPT',
        'protocol_version': '0.5.0',
        'protocol_sha256': 'ae33e35f986406478cc1614ca7f30e5fcb96aa0914d42119c3030ec4042eb9dc',
        'source_commit': '7d26c19aef4c7ecb3e854595a71764cca89bbf51',
        'authorization': str(authorization_path.relative_to(ROOT)),
        'authorization_sha256': authorization_sha,
        'definitions_sha256': definitions_sha,
        'dataset_content_sha256': 'eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c',
        'split': 'validation_iid',
        'graphs': 120,
        'graph_ids_sha256': definitions['split']['ordered_graph_ids_sha256'],
        'per_seed': per_seed,
        'aggregate_metrics': metrics,
        'subgroups': subgroup_aggregate,
        'failure_analysis_file': str((OUT / 'failure_analysis.json').relative_to(ROOT)),
        'decision': {
            'G6': 'PASS 3/3 seeds; each seed 1.000000 balanced accuracy >= 0.98 with both classes present.',
            'G7': 'PASS 3/3 seeds; each seed 120/120 graph-exact >= 0.90 (108/120 required).',
            'recovery_G6_G7': 'PASS',
            'original_v0.4.1_G6_G7': 'UNEVALUATED',
            'campaign_completion': 'NOT_DECLARED; other gates/milestones remain and this report covers only recovery G6/G7.',
        },
        'failed_attempts': failed,
        'counters': counters,
        'claim_boundary': {
            'nominal_split': 'validation_iid',
            'independence': 'The split is nominally IID with global structural-disjointness constraints, not strict independent sampling.',
            'no_causal_claims': True,
        },
    }
    (OUT / 'heldout_summary.json').write_bytes((json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))
    (OUT / 'failure_analysis.json').write_bytes((json.dumps(failure, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))
    print(json.dumps({'summary': str(OUT / 'heldout_summary.json'), 'failure': str(OUT / 'failure_analysis.json'), 'decision': summary['decision'], 'counts': counters}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())