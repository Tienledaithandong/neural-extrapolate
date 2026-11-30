"""BFS-MPNN-GRU-64 and its two inference modes.

The model is a shared recurrent message-passing network. The explicit visited
state is hard and monotone; the latent GRU state is never treated as an oracle
hidden state. Gradients flow through the raw logits and the latent recurrence;
the hard state threshold itself is non-differentiable.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class BFSRollout:
    """All prediction representations kept separate for evaluation."""

    raw_logits: Tensor
    raw_visited: Tensor
    corrected_visited: Tensor
    derived_frontier: Tensor
    aux_frontier_logits: Tensor
    aux_frontier_pred: Tensor
    monotonicity_interventions: Tensor
    initial_visited: Tensor


class BFSMPNNGru(nn.Module):
    """Small recurrent message-passing BFS reasoner.

    Shapes:
      node_mask: [B, N] boolean
      source: [B] integer node index
      edge_index: [2, E] local node indices
      edge_batch: [E] graph index for each edge
      visited_sequence: [B, T, N] oracle states at the start of each round

    The encoder is applied to the current raw node features at every round
    and supplies message embeddings. The GRU input is the raw three-feature
    state concatenated with the MAX-aggregated message. Empty incoming
    neighborhoods aggregate to zero. Isolated nodes still update their latent
    state from their own features.
    """

    def __init__(self, hidden_dim: int = 64) -> None:
        super().__init__()
        if hidden_dim != 64:
            raise ValueError("the frozen Phase 1A architecture requires hidden_dim=64")
        self.hidden_dim = hidden_dim
        self.encoder = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.message = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.gru = nn.GRU(3 + hidden_dim, hidden_dim)
        self.visited_head = nn.Linear(hidden_dim, 1)
        self.frontier_head = nn.Linear(hidden_dim, 1)
        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        """Use the frozen Xavier/zero-bias initialization instead of framework defaults."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GRU):
                for name in ("weight_ih_l0", "weight_hh_l0"):
                    nn.init.xavier_uniform_(getattr(module, name))
                for name in ("bias_ih_l0", "bias_hh_l0"):
                    nn.init.zeros_(getattr(module, name))

    def forward(
        self,
        edge_index: Tensor,
        edge_batch: Tensor,
        node_mask: Tensor,
        source: Tensor,
        *,
        mode: str,
        steps: int | None = None,
        visited_sequence: Tensor | None = None,
        frontier_sequence: Tensor | None = None,
    ) -> BFSRollout:
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2, E]")
        if node_mask.dim() != 2 or node_mask.dtype != torch.bool:
            raise ValueError("node_mask must be bool [B, N]")
        batch_size, num_nodes = node_mask.shape
        if source.shape != (batch_size,):
            raise ValueError("source must have shape [B]")
        if edge_batch.shape != (edge_index.size(1),):
            raise ValueError("edge_batch must have shape [E]")
        if edge_index.numel() and (
            int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes
        ):
            raise ValueError("edge_index contains an invalid local node")
        if edge_batch.numel() and (
            int(edge_batch.min()) < 0 or int(edge_batch.max()) >= batch_size
        ):
            raise ValueError("edge_batch contains an invalid graph index")
        if mode not in {"oracle_conditioned", "autonomous"}:
            raise ValueError("mode must be oracle_conditioned or autonomous")
        if mode == "oracle_conditioned":
            if visited_sequence is None:
                raise ValueError("oracle_conditioned mode requires visited_sequence")
            if visited_sequence.dim() != 3 or visited_sequence.shape[0] != batch_size:
                raise ValueError("visited_sequence must have shape [B, T, N]")
            if visited_sequence.shape[2] != num_nodes:
                raise ValueError("visited_sequence has the wrong node dimension")
            steps = int(visited_sequence.size(1))
        else:
            if steps is None or int(steps) < 1:
                raise ValueError("autonomous mode requires a positive steps value")
            steps = int(steps)
        if source.numel() and (int(source.min()) < 0 or int(source.max()) >= num_nodes):
            raise ValueError("source is outside the padded node dimension")

        initial = torch.zeros_like(node_mask, dtype=torch.bool)
        initial.scatter_(1, source.unsqueeze(1), True)
        initial = initial & node_mask
        previous_corrected = initial.clone()
        if mode == "oracle_conditioned":
            assert visited_sequence is not None
            current_visited = visited_sequence[:, 0, :].bool() & node_mask
            previous_frontier = initial.clone()
            if frontier_sequence is not None:
                previous_frontier = frontier_sequence[:, 0, :].bool() & node_mask
        else:
            assert steps is not None
            current_visited = initial.clone()
            previous_frontier = initial.clone()

        source_feature = initial.to(dtype=torch.float32)
        latent = torch.zeros(
            batch_size * num_nodes,
            self.hidden_dim,
            dtype=torch.float32,
            device=node_mask.device,
        )
        raw_logits: list[Tensor] = []
        raw_predictions: list[Tensor] = []
        corrected_predictions: list[Tensor] = []
        derived_frontiers: list[Tensor] = []
        aux_logits: list[Tensor] = []
        aux_predictions: list[Tensor] = []
        interventions: list[Tensor] = []

        for step in range(steps):
            features = torch.stack(
                (
                    current_visited.to(dtype=torch.float32),
                    previous_frontier.to(dtype=torch.float32),
                    source_feature,
                ),
                dim=-1,
            )
            flat_features = features.reshape(batch_size * num_nodes, 3)
            encoded = self.encoder(flat_features)
            if edge_index.size(1):
                src = edge_batch * num_nodes + edge_index[0]
                dst = edge_batch * num_nodes + edge_index[1]
                messages = self.message(torch.cat((encoded[src], encoded[dst]), dim=1))
                # Start at zero, then reduce only observed incoming messages.
                # With include_self=False an empty neighborhood stays zero and a
                # nonempty neighborhood cannot acquire a synthetic zero message.
                aggregate = torch.zeros_like(encoded)
                aggregate.scatter_reduce_(
                    0,
                    dst.unsqueeze(1).expand(-1, self.hidden_dim),
                    messages,
                    reduce="amax",
                    include_self=False,
                )
            else:
                aggregate = torch.zeros_like(encoded)
            gru_input = torch.cat((flat_features, aggregate), dim=1).unsqueeze(0)
            latent = latent.unsqueeze(0)
            updated, _ = self.gru(gru_input, latent)
            latent = updated.squeeze(0)
            visited_logit = self.visited_head(latent).reshape(batch_size, num_nodes)
            aux_logit = self.frontier_head(latent).reshape(batch_size, num_nodes)
            raw = (visited_logit > 0.0) & node_mask
            intervention = previous_corrected & ~raw & node_mask
            corrected = (previous_corrected | raw) & node_mask
            frontier = corrected & ~previous_corrected & node_mask
            raw_logits.append(visited_logit)
            raw_predictions.append(raw)
            corrected_predictions.append(corrected)
            derived_frontiers.append(frontier)
            aux_logits.append(aux_logit)
            aux_predictions.append((aux_logit > 0.0) & node_mask)
            interventions.append(intervention)
            previous_corrected = corrected
            if mode == "oracle_conditioned":
                assert visited_sequence is not None
                if step + 1 < steps:
                    next_visited = visited_sequence[:, step + 1, :].bool() & node_mask
                    if frontier_sequence is not None:
                        next_frontier = frontier_sequence[:, step + 1, :].bool() & node_mask
                    else:
                        next_frontier = next_visited & ~current_visited & node_mask
                    current_visited = next_visited
                    previous_frontier = next_frontier
            else:
                current_visited = corrected
                previous_frontier = frontier

        return BFSRollout(
            raw_logits=torch.stack(raw_logits, dim=1),
            raw_visited=torch.stack(raw_predictions, dim=1),
            corrected_visited=torch.stack(corrected_predictions, dim=1),
            derived_frontier=torch.stack(derived_frontiers, dim=1),
            aux_frontier_logits=torch.stack(aux_logits, dim=1),
            aux_frontier_pred=torch.stack(aux_predictions, dim=1),
            monotonicity_interventions=torch.stack(interventions, dim=1),
            initial_visited=initial,
        )

    @staticmethod
    def trainable_parameter_count() -> int:
        return 42_498


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


__all__ = ["BFSMPNNGru", "BFSRollout", "count_trainable_parameters"]
