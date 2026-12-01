#!/usr/bin/env python
"""Build the deterministic SHA-256 manifest for the held-out evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / 'results/phase1a/recovery_evaluation'
MANIFEST = OUT / 'evidence_manifest.json'

FROZEN = {
    'configs/phase1a/proposed_protocol_v0.5.0.json': 'protocol',
    'authorization/phase1a_recovery_heldout_v0.5.0.json': 'authorization',
    'data/phase1a/v0.4.1-d1/inputs.npz': 'dataset_inputs',
    'data/phase1a/v0.4.1-d1/targets.npz': 'dataset_targets',
    'data/phase1a/v0.4.1-d1/manifest.json': 'dataset_manifest',
    'results/phase1a/recovery-r001/checkpoint.pt': 'checkpoint_seed42',
    'results/phase1a/recovery-r001/checkpoint_selection.json': 'checkpoint_selection_seed42',
    'results/phase1a/recovery-r001/run_manifest.json': 'training_manifest_seed42',
    'results/phase1a/recovery-r002/checkpoint.pt': 'checkpoint_seed43',
    'results/phase1a/recovery-r002/checkpoint_selection.json': 'checkpoint_selection_seed43',
    'results/phase1a/recovery-r002/run_manifest.json': 'training_manifest_seed43',
    'results/phase1a/recovery-r003/checkpoint.pt': 'checkpoint_seed44',
    'results/phase1a/recovery-r003/checkpoint_selection.json': 'checkpoint_selection_seed44',
    'results/phase1a/recovery-r003/run_manifest.json': 'training_manifest_seed44',
    'src/models/bfs_mpnn_gru.py': 'model_semantics',
    'src/training/phase1a.py': 'dataset_and_batch_semantics',
    'src/evaluation/phase1a.py': 'metric_primitives',
    'src/evaluation/phase1a_checkpoint.py': 'evaluator',
    'docs/phase1a/EVALUATION_PROTOCOL.md': 'metric_protocol',
    'docs/phase1a/PHASE1A_RECOVERY_AMENDMENT.md': 'recovery_contract',
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path: Path, kind: str) -> dict[str, Any]:
    return {
        'path': path.relative_to(ROOT).as_posix(),
        'kind': kind,
        'bytes': path.stat().st_size,
        'sha256': sha(path),
    }


def main() -> int:
    artifacts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for relative, kind in FROZEN.items():
        path = ROOT / relative
        if not path.is_file():
            raise RuntimeError(f'missing frozen artifact: {relative}')
        artifacts.append(record(path, kind))
        seen.add(path.relative_to(ROOT).as_posix())
    for path in sorted(OUT.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path == MANIFEST:
            continue
        relative = path.relative_to(ROOT).as_posix()
        if relative in seen:
            continue
        artifacts.append(record(path, 'heldout_evaluation_evidence'))
        seen.add(relative)
    artifacts.sort(key=lambda item: item['path'])
    if len(artifacts) != len(seen):
        raise RuntimeError('duplicate evidence paths')
    summary = json.loads((OUT / 'heldout_summary.json').read_text(encoding='utf-8'))
    manifest = {
        'manifest_version': 1,
        'source_commit': '7d26c19aef4c7ecb3e854595a71764cca89bbf51',
        'protocol_sha256': 'ae33e35f986406478cc1614ca7f30e5fcb96aa0914d42119c3030ec4042eb9dc',
        'authorization_sha256': 'c2501d13303c451fbbe5c4a2f266f03a4e2fd5eb33e45ebfc4bd1ce48cab9583',
        'definitions_sha256': '50aa786f6da64de26a28de332841fa0bd356c377bfa70d629dd01860f15853cb',
        'artifacts': artifacts,
        'counts': {
            'artifacts': len(artifacts),
            'evaluation_results': 3,
            'per_graph_array_files': 3,
            'heldout_graphs_per_seed': 120,
            'seeds': 3,
            'total_bytes': sum(int(item['bytes']) for item in artifacts),
        },
        'decision': summary['decision'],
        'counters': summary['counters'],
        'verification': {
            'pytest': '115 passed',
            'ruff_new_evaluation_scripts': 'pass',
            'ruff_repository_wide': '7 pre-existing findings in results/phase1a/recovery_preparation/launch; not modified',
            'mypy_src_experiments_tests': '49 files; success',
            'mypy_new_evaluation_scripts': '5 files; success',
            'checkpoint_bytes_unchanged': True,
            'parameter_state_unchanged': True,
            'optimizer_state_unchanged': True,
            'new_optimizer_steps': 0,
            'gpu_experiments': 0,
        },
        'failed_attempt': 'results/phase1a/recovery_evaluation/failed_attempts.json',
        'notes': [
            'The three result files are the single successful primary evaluation for each registered seed.',
            'R001 attempt 1 failed after its forward pass and before metrics or arrays were written; it is preserved and not used for selection.',
            'The 360 primary checkpoint-graph evaluations exclude the 120 forward passes of the failed attempt; total physical passes were 480.',
            'G6/G7 pass for recovery v0.5.0 only. Original v0.4.1 remains UNEVALUATED and campaign completion is not declared.',
        ],
    }
    MANIFEST.write_bytes((json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))
    print(json.dumps({'manifest': str(MANIFEST.relative_to(ROOT)), 'sha256': sha(MANIFEST), 'bytes': MANIFEST.stat().st_size, 'artifacts': len(artifacts), 'total_bytes': manifest['counts']['total_bytes']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())