from __future__ import annotations

from pathlib import Path

import torch

from evaluation.phase1a import first_reach_from_rollout, permutation_equivariance_metrics
from models.bfs_mpnn_gru import BFSMPNNGru, count_trainable_parameters
from training.losses import bfs_loss, compute_positive_weights


def _path_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]], dtype=torch.long
    )
    edge_batch = torch.zeros(6, dtype=torch.long)
    node_mask = torch.ones(1, 4, dtype=torch.bool)
    source = torch.tensor([0], dtype=torch.long)
    visited = torch.tensor(
        [
            [
                [True, False, False, False],
                [True, True, False, False],
                [True, True, True, False],
                [True, True, True, True],
            ]
        ],
        dtype=torch.bool,
    )
    return edge_index, edge_batch, node_mask, source, visited


def _frontier(visited: torch.Tensor) -> torch.Tensor:
    frontier = torch.zeros_like(visited)
    frontier[:, 0, :] = visited[:, 0, :]
    frontier[:, 1:, :] = visited[:, 1:, :] & ~visited[:, :-1, :]
    return frontier


def test_parameter_count_is_exact() -> None:
    model = BFSMPNNGru()
    assert count_trainable_parameters(model) == 42_498
    assert BFSMPNNGru.trainable_parameter_count() == 42_498


def test_all_biases_start_at_zero() -> None:
    model = BFSMPNNGru()
    biases = [parameter for name, parameter in model.named_parameters() if name.endswith("bias")]
    assert biases
    assert all(not bool(parameter.any()) for parameter in biases)


def test_oracle_and_autonomous_shapes_and_representations() -> None:
    edge_index, edge_batch, node_mask, source, visited = _path_inputs()
    model = BFSMPNNGru().eval()
    with torch.no_grad():
        oracle = model(
            edge_index,
            edge_batch,
            node_mask,
            source,
            mode="oracle_conditioned",
            visited_sequence=visited[:, :-1],
            frontier_sequence=_frontier(visited)[:, :-1],
        )
        autonomous = model(
            edge_index, edge_batch, node_mask, source, mode="autonomous", steps=3
        )
    assert oracle.raw_logits.shape == (1, 3, 4)
    assert autonomous.corrected_visited.shape == (1, 3, 4)
    assert torch.all(oracle.corrected_visited >= oracle.raw_visited)
    assert torch.all(autonomous.corrected_visited[:, 1:] >= autonomous.corrected_visited[:, :-1])


def test_oracle_truth_is_not_silently_counted_as_corrected_prediction() -> None:
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    edge_batch = torch.zeros(2, dtype=torch.long)
    node_mask = torch.ones(1, 2, dtype=torch.bool)
    source = torch.tensor([0], dtype=torch.long)
    oracle_visited = torch.tensor(
        [[[True, False], [True, True]]], dtype=torch.bool
    )
    oracle_frontier = _frontier(oracle_visited)
    model = BFSMPNNGru().eval()
    with torch.no_grad():
        model.visited_head.weight.zero_()
        model.visited_head.bias.zero_()
        output = model(
            edge_index,
            edge_batch,
            node_mask,
            source,
            mode="oracle_conditioned",
            visited_sequence=oracle_visited,
            frontier_sequence=oracle_frontier,
        )
    assert not bool(output.raw_visited.any())
    assert output.corrected_visited.tolist() == [
        [[True, False], [True, False]]
    ]


def test_batch_and_single_graph_runs_are_identical() -> None:
    edge_index, _, node_mask, source, visited = _path_inputs()
    model = BFSMPNNGru().eval()
    batch_edges = torch.cat((edge_index, edge_index), dim=1)
    batch_index = torch.cat((torch.zeros(6, dtype=torch.long), torch.ones(6, dtype=torch.long)))
    batch_mask = node_mask.expand(2, -1).clone()
    batch_source = torch.tensor([0, 0], dtype=torch.long)
    batch_visited = visited.expand(2, -1, -1).clone()
    with torch.no_grad():
        single = model(
            edge_index,
            torch.zeros(6, dtype=torch.long),
            node_mask,
            source,
            mode="oracle_conditioned",
            visited_sequence=visited[:, :-1],
            frontier_sequence=_frontier(visited)[:, :-1],
        )
        batched = model(
            batch_edges,
            batch_index,
            batch_mask,
            batch_source,
            mode="oracle_conditioned",
            visited_sequence=batch_visited[:, :-1],
            frontier_sequence=_frontier(batch_visited)[:, :-1],
        )
    assert torch.allclose(single.raw_logits[0], batched.raw_logits[0], atol=1e-6)
    assert torch.allclose(single.raw_logits[0], batched.raw_logits[1], atol=1e-6)


def test_permutation_equivariance_is_exact_after_unpermuting() -> None:
    edge_index, edge_batch, node_mask, source, visited = _path_inputs()
    reorder = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    old_to_new = torch.argsort(reorder)
    inverse = torch.argsort(reorder)
    permuted_edges = old_to_new[edge_index]
    model = BFSMPNNGru().eval()
    with torch.no_grad():
        original = model(
            edge_index,
            edge_batch,
            node_mask,
            source,
            mode="oracle_conditioned",
            visited_sequence=visited[:, :-1],
            frontier_sequence=_frontier(visited)[:, :-1],
        )
        permuted = model(
            permuted_edges,
            edge_batch,
            node_mask,
            old_to_new[source],
            mode="oracle_conditioned",
            visited_sequence=visited[:, :-1][:, :, reorder],
            frontier_sequence=_frontier(visited)[:, :-1][:, :, reorder],
        )
    metrics = permutation_equivariance_metrics(
        original.raw_logits,
        permuted.raw_logits,
        original.corrected_visited,
        permuted.corrected_visited,
        inverse,
        node_mask,
        original_frontier=original.derived_frontier,
        permuted_frontier=permuted.derived_frontier,
    )
    assert metrics["hard_state_mismatches"] == 0
    assert metrics["passed"] == 1


def test_monotonicity_correction_preserves_visited_state() -> None:
    edge_index, edge_batch, node_mask, source, visited = _path_inputs()
    model = BFSMPNNGru().eval()
    with torch.no_grad():
        model.visited_head.weight.zero_()
        model.visited_head.bias.fill_(-10.0)
        output = model(
            edge_index,
            edge_batch,
            node_mask,
            source,
            mode="oracle_conditioned",
            visited_sequence=visited[:, :-1],
            frontier_sequence=_frontier(visited)[:, :-1],
        )
    assert not bool(output.raw_visited.any())
    assert output.corrected_visited[:, :, 0].all()
    assert int(output.monotonicity_interventions.sum().item()) == 3


def test_loss_is_finite_and_backward_reaches_all_heads() -> None:
    edge_index, edge_batch, node_mask, source, visited = _path_inputs()
    frontier = _frontier(visited)
    model = BFSMPNNGru()
    output = model(
        edge_index,
        edge_batch,
        node_mask,
        source,
        mode="oracle_conditioned",
        visited_sequence=visited[:, :-1],
        frontier_sequence=frontier[:, :-1],
    )
    time_mask = torch.ones(1, 4, dtype=torch.bool)
    visited_weight, frontier_weight = compute_positive_weights(
        visited, frontier, node_mask, time_mask
    )
    loss = bfs_loss(
        output,
        visited,
        frontier,
        node_mask,
        time_mask,
        visited_positive_weight=visited_weight,
        frontier_positive_weight=frontier_weight,
        frontier_loss_weight=1.0,
    )
    assert torch.isfinite(loss.total)
    torch.autograd.backward(loss.total)
    assert model.visited_head.weight.grad is not None
    assert model.frontier_head.weight.grad is not None
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert all(
        bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
        if parameter.grad is not None
    )


def test_checkpoint_round_trip_is_deterministic(tmp_path: Path) -> None:
    edge_index, edge_batch, node_mask, source, _visited = _path_inputs()
    model = BFSMPNNGru().eval()
    path = tmp_path / "checkpoint.pt"
    torch.save(model.state_dict(), path)
    restored = BFSMPNNGru().eval()
    restored.load_state_dict(torch.load(path, weights_only=True))
    with torch.no_grad():
        original = model(
            edge_index,
            edge_batch,
            node_mask,
            source,
            mode="autonomous",
            steps=3,
        )
        reloaded = restored(
            edge_index,
            edge_batch,
            node_mask,
            source,
            mode="autonomous",
            steps=3,
        )
    assert torch.equal(original.raw_logits, reloaded.raw_logits)


def test_autonomous_first_reach_uses_corrected_state() -> None:
    edge_index, edge_batch, node_mask, source, _visited = _path_inputs()
    model = BFSMPNNGru().eval()
    with torch.no_grad():
        output = model(
            edge_index,
            edge_batch,
            node_mask,
            source,
            mode="autonomous",
            steps=3,
        )
    first = first_reach_from_rollout(output.initial_visited, output.corrected_visited)
    assert first.shape == (1, 4)
    assert first[0, 0].item() == 0
    assert torch.all(output.corrected_visited[:, 1:] >= output.corrected_visited[:, :-1])
