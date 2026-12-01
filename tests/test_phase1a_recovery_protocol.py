from __future__ import annotations

import json
from pathlib import Path

from data.dataset import file_sha256

REPO = Path(__file__).resolve().parents[1]
V041 = REPO / 'configs/phase1a/proposed_protocol_v0.4.1.json'
V050 = REPO / 'configs/phase1a/proposed_protocol_v0.5.0.json'
VIEW = REPO / 'data/phase1a/v0.4.1-d1-train-view/manifest.json'


def test_recovery_protocol_is_fixed_and_separately_bound() -> None:
    protocol = json.loads(V050.read_text(encoding='utf-8'))
    assert protocol['version'] == '0.5.0'
    assert protocol['campaign'] == 'phase1a-r'
    assert protocol['authorization']['training'] is False
    assert protocol['authorization']['authorized_training_runs'] == 0
    training = protocol['training']
    assert training['main_steps'] == 2500
    assert training['fixed_budget'] is True
    assert training['required_completion_steps'] == 2500
    assert training['evaluation_points'] == [500, 1000, 1500, 2000, 2500]
    assert training['eval_every'] == 500
    assert training['early_stop_patience_evals'] is None
    assert training['checkpoint_policy'] == 'final_fixed_budget'
    assert training['cpu_math_threads'] == 8
    assert training['device'] == 'cpu'
    assert training['precision'] == 'FP32'
    assert training['runs_proposed'] == 3
    assert training['total_optimizer_steps_max'] == 7500
    assert protocol['resources']['total_training_seconds_max'] == 5400
    assert protocol['resources']['checkpoint_storage_mb_max'] == 100
    assert protocol['dataset']['generation_protocol_sha256'] == (
        '4f0c7e040c04797633cb6b1f0cea92e0083152bcae4330d1cf4e59a9b7d17b09'
    )
    assert protocol['gates']['G6_original_v041'].startswith('UNEVALUATED')
    assert protocol['gates']['G7_original_v041'].startswith('UNEVALUATED')


def test_recovery_protocol_hash_and_historical_bindings_are_frozen() -> None:
    assert file_sha256(V041) == (
        '4f0c7e040c04797633cb6b1f0cea92e0083152bcae4330d1cf4e59a9b7d17b09'
    )
    assert file_sha256(V050) == (
        'ae33e35f986406478cc1614ca7f30e5fcb96aa0914d42119c3030ec4042eb9dc'
    )
    view = json.loads(VIEW.read_text(encoding='utf-8'))
    assert view['protocol_sha256'] == file_sha256(V041)
    assert view['parent']['content_sha256'] == (
        'eb1b791f6a2dc36e175896e28563987d727ad19bdb0d38094cf9f108c188263c'
    )


def test_candidate_authorizations_are_independent_and_not_executable() -> None:
    protocol_hash = file_sha256(V050)
    expected = {'r001': 42, 'r002': 43, 'r003': 44}
    for name, seed in expected.items():
        path = REPO / f'authorization/phase1a_recovery_{name}.candidate.json'
        auth = json.loads(path.read_text(encoding='utf-8'))
        assert auth['human_approved'] is False
        assert auth['execution_approval_recorded'] is False
        assert auth['training'] is False
        assert auth['dataset_access'] is False
        assert auth['protocol_sha256'] == protocol_hash
        assert auth['max_optimizer_steps'] == 2500
        assert auth['required_completion_steps'] == 2500
        assert auth['cpu_math_threads'] == 8
        assert auth['device'] == 'cpu'
        assert auth['precision'] == 'FP32'
        assert auth['approved_seeds'] == [seed]
        assert auth['output'] == f'results/phase1a/recovery-{name}'
        assert auth['ood_generation'] is False
        assert auth['ood_evaluation'] is False