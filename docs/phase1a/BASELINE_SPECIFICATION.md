# Phase 1A Baseline Specification

Status: proposed-pending-execution-approval; the model, losses, metrics, and
training infrastructure are implemented but no formal dataset, training run,
optimizer step, or checkpoint from a run exists. Primary task: synchronous BFS
on finite sparse graphs.

This specification defines one learned baseline. It is deliberately the
smallest architecture that exposes the scientific question. No architecture
search, attention, transformer, pretrained model, graph positional encoding,
or extra head is authorized in Phase 1A.

## 1. Design summary

| Component | Choice |
|---|---|
| Architecture | Encode-process-decode recurrent MPNN |
| Hidden dimension | 64 |
| Node input features | 3: visited, frontier, source indicator |
| Encoder | 2-layer MLP, 3 -> 64 -> 64, ReLU |
| Message function | 2-layer MLP, 128 -> 64 -> 64, ReLU |
| Message direction | along each directed arc u -> v |
| Aggregation | MAX over incoming messages; empty neighborhood -> zero |
| Update | GRU with input 67 and hidden 64 |
| Decoder | visited logit and auxiliary frontier logit |
| Weight sharing | one processor applied at every round |
| Rollout state | explicit hard visited/frontier state plus latent GRU state |
| Trainable parameters | 42,498 (analytical; verify at runtime) |
| Precision | FP32 |

The model is called `BFS-MPNN-GRU-64` in planning documents. This is a
descriptive label, not a novelty claim.

## 2. Why an explicit state interface is used

A GRU hidden vector has no ground-truth intermediate value. Feeding an
oracle visited mask into the input of an arbitrary GRU does not create an
oracle hidden state. If the hidden vector is carried across rounds, its
contents remain a learned, unobservable function of the model and the
inputs.

The baseline therefore exposes an explicit algorithmic state:

```text
x_v(t) = [ r_v(t), f_v(t), source_v ]
```

where `r` is visited, `f` is frontier, and `source` is a fixed indicator.
The GRU still has an unobservable latent component, but the algorithmic
state that is fed back during autonomous rollout is observable and can be
compared with the oracle. This makes the learnability question testable
without pretending that the latent state is observed.

At `t = 0`, `r = f = source`. The model is given the exact initial state.
It predicts rounds `t = 1, ..., n` only. The initial state is not a target.

## 3. Graph batch representation

Let a batch contain `B` graphs. Nodes are padded to a common node dimension
`N = max_g n_g`; no dense adjacency matrix is materialized.

| Tensor | Shape | Meaning |
|---|---|---|
| `edge_index` | `[2, E]`, int64 | row 0 source, row 1 destination; arcs offset per graph |
| `edge_batch` | `[E]`, int64 | graph index for every arc |
| `node_mask` | `[B, N]`, bool | true for real nodes, false for padded positions |
| `source` | `[B]`, int64 | source node index per graph |
| `x` | `[B, N, 3]`, float32 | `[visited, frontier, source]` |
| `h` | `[B, N, 64]`, float32 | latent node state |

`E` counts directed arcs. Undirected graphs contribute two arcs per edge.
There are no cross-graph arcs. Padding positions are masked, carry no target,
and never enter a loss. `T_max(g) = n_g`; a batched rollout loops
`t = 1, ..., max_g n_g`. Metrics are computed only for `t <= n_g`; later
positions are masked. The global loop bound is a batch implementation
detail, not an oracle depth.

## 4. Encoder

```text
x_v(t) = [ r_v(t), f_v(t), source_v ]
z_v(t) = ReLU( W_e2 ReLU( W_e1 x_v(t) + b_e1 ) + b_e2 )
h_v(0) = 0
```

`W_e1` is `[64, 3]`, `W_e2` is `[64, 64]`. The latent GRU state starts at
exactly zero for every node and batch. The encoded per-round features `z`
supply incoming messages; the raw current features `x` are concatenated with
the aggregated message as the GRU input. The latent state is not initialized
from the encoded initial state.

Why encode `source` instead of hard-coding source visited forever? The
source indicator is an input feature and the monotonic rollout rule
preserves it. The model must still learn when its neighbors become
visited. Hard-coding the whole initial state at every round would remove
the transition-learning problem.

## 5. Processor

At round `t`, for every arc `(u, v)`:

```text
m_{u -> v}(t) = ReLU( W_m2 ReLU( W_m1 [z_u(t); z_v(t)] + b_m1 ) + b_m2 )
```

Messages use the encoded current features `z`, not the GRU latent state
`h`; the latent state enters only through the GRU update. `W_m1` is `[64, 128]`, `W_m2` is `[64, 64]`. The final ReLU makes every
message nonnegative. The implementation still excludes the zero initial value
from the reduction, so the empty-neighborhood value is explicit rather than a
side effect of message nonnegativity.

For each destination `v`:

```text
a_v(t) = max_{u in N^-(v)} m_{u -> v}(t)    if N^-(v) is nonempty
a_v(t) = 0                                  otherwise
```

In a batch, this is a segmented maximum over destination indices. The
implementation uses `torch.zeros(...).scatter_reduce_(0, dst, messages,
"amax", include_self=False)`. The zero-initialized output remains zero when a
destination has no observed incoming message. No self-loop is added;
persistence is carried by the GRU hidden state and the explicit `r_v(t)`
input.

The GRU update is

```text
input_v(t) = [ x_v(t); a_v(t) ]
h_v(t+1) = GRU( input_v(t), h_v(t) )
```

with input dimension `3 + 64 = 67` and hidden dimension 64; the raw three
features precede the aggregated message. The same GRU and the same message
MLP are used at every round.

## 6. Decoder and hard state

Two linear heads read the updated hidden state:

```text
logit_r,v(t+1) = w_r^T h_v(t+1) + b_r
logit_f,v(t+1) = w_f^T h_v(t+1) + b_f
```

Both outputs are `[N]`. The visited head is the primary output. The
frontier head is an auxiliary training signal.

During autonomous rollout, visited state is monotone:

```text
r_hat_v(t+1) = r_hat_v(t) OR ( sigmoid(logit_r,v(t+1)) > 0.5 )
f_hat_v(t+1) = r_hat_v(t+1) AND NOT r_hat_v(t)
x_hat_v(t+1) = [ r_hat_v(t+1), f_hat_v(t+1), source_v ]
```

The frontier fed back and evaluated is derived from the visited state, not
taken from the auxiliary head. This guarantees that visited and frontier
are mutually consistent. The auxiliary frontier head is reported only as a
diagnostic; it cannot create a node that the visited head did not create.

Monotonicity is a known BFS invariant. It is an architectural/decoding
constraint, not a learned transition and not an oracle input. It also
prevents the model from un-visiting a node, which the exact algorithm never
does.

The raw thresholded state is `1[logit > 0]` before OR-correction. The
corrected state is the OR above. Even in oracle-conditioned mode, the
corrected state uses the previous corrected prediction, never the oracle
visited target; oracle truth enters only through the observed input and the
comparison target. Every intervention is recorded; raw and corrected
correctness are separate outputs. A prediction that is only correct
after correction is not counted as raw correctness. The corrected state is
used for autonomous rollout and graph-exact first-reach gates; the raw state
is used for raw balanced accuracy and G6.

The first predicted reach time is

```text
tau_hat(v) = first t >= 0 with r_hat_v(t) = 1,
```
or `-1`/`never` if the node is not visited by `T_max(g) = n_g`.

## 7. Oracle-conditioned evaluation and autonomous rollout

Three modes must be kept distinct.

### 7.1 Oracle-conditioned transitions (`oracle_conditioned`)

At each round, replace the model input state with the oracle state
`x_v(t)`, but carry the model hidden state `h_v(t)` from the previous
oracle-conditioned round. Predict `x_v(t+1)` and compare it with the oracle.

This is the **oracle-conditioned transition error with latent carryover**.
It conditions on the correct observed state, but the hidden state carries
history and is not an oracle hidden state. It is therefore not a pure local
one-step transition error and does not define a Markovian model. Reports
must use that exact label and must not describe the result as a local or
memoryless error.

### 7.2 State-reset diagnostic (not implemented in Phase 1A)

Re-encode the oracle state at each round and discard the latent history.
This is an explicit-state Markovian diagnostic, not the recurrent model.
It would require a separate specification and is not trained or reported
as the baseline. It is mentioned here so that no future comparison silently
labels a reset model as the recurrent model.

### 7.3 Autonomous rollout

Feed only the initial state at `t = 0`; thereafter feed the model hard
states from Section 6. No oracle state, depth, convergence time, or target
is available. This is the primary execution mode for learnability and
graph-exact metrics.

## 8. Analytical parameter count

| Component | Calculation | Parameters |
|---|---:|---:|
| Encoder first layer | `3*64 + 64` | 256 |
| Encoder second layer | `64*64 + 64` | 4,160 |
| Message first layer | `128*64 + 64` | 8,256 |
| Message second layer | `64*64 + 64` | 4,160 |
| GRU input weights | `3*67*64` | 12,864 |
| GRU hidden weights | `3*64*64` | 12,288 |
| GRU biases | `3*2*64` | 384 |
| Visited decoder | `64 + 1` | 65 |
| Frontier decoder | `64 + 1` | 65 |
| **Total** | | **42,498** |

The GRU calculation uses the standard three gates and both bias vectors:

```text
3 * (67*64 + 64*64 + 2*64) = 25,536.
```

The total is

```text
4,416 + 12,416 + 25,536 + 130 = 42,498.
```

The runtime check must sum `p.numel()` for all trainable parameters and
reject any mismatch. The cap is 1,000,000; the baseline uses 4.25% of it.

## 9. Initialization and determinism

- Every run constructs a fresh `BFS-MPNN-GRU-64`; no checkpoint, weight, or
  optimizer state is inherited across seeds or stages. Tiny and main runs are
  separate fresh initializations.
- Set Python, NumPy, and PyTorch seeds from the model seed before model
  construction and data-order generation.
- Initialize every Linear weight and every GRU `weight_ih`/`weight_hh` with
  Xavier uniform; initialize every bias to zero.
- Do not use dropout, layer normalization, batch normalization, or learned
  positional embeddings.
- Use FP32 everywhere. No autocast, mixed precision, or TF32.
- Use deterministic data order: a seeded permutation of training graph
  identifiers, reshuffled each epoch with a recorded generator state.
- Set `torch.use_deterministic_algorithms(True)` and
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` for the reproducibility run. If an
  operation has no deterministic implementation, record the fallback and
  run the exact-repeat check on CPU.

## 10. Training protocol

| Item | Proposed value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.01 |
| Betas | default `(0.9, 0.999)` |
| Epsilon | default `1e-8` |
| Batch size | 32 graphs |
| Gradient clipping | global norm 1.0 |
| Loss | BCEWithLogits(visited) + BCEWithLogits(frontier_aux) |
| Positive weights | train-set `neg/pos`, clipped to `[1, 100]`, separate for visited and frontier |
| BPTT | full rollout, at most 32 rounds |
| Main budget | 20,000 optimizer steps per seed |
| Tiny-overfit budget | 5,000 optimizer steps per seed |
| Evaluation interval | every 500 steps |
| Early stopping | patience 10 evaluations without improving the lexicographic internal-tune criterion (main runs); tiny stops at first all-exact checkpoint |
| Seeds | 42, 43, 44 |

Training uses `oracle_conditioned` inputs with the exact label
**oracle-conditioned transition error with latent carryover**. No scheduled
sampling is used in Phase 1A; it
would add an unregistered curriculum variable. The loss is applied at every
round `t = 1, ..., n_g` and every node, including unreachable nodes, whose
visited/frontier targets are zero.

The 240-graph train pool is split once into 192 optimization graphs and 48
internal tune graphs; the tune split is selected by the deterministic
graph-grouped rule in the data protocol. Main-run checkpoint selection uses
internal tune graph-exact first-reach accuracy (corrected autonomous), then
raw-thresholded balanced visited-state accuracy under oracle-conditioned
inputs, then lower internal tune loss. IID validation is never consulted
for early stopping, checkpoint selection, or seed selection.

Tiny-overfit runs are a learnability check, not a generalization estimate.
They are evaluated on all 12 tiny graphs every 500 steps and stop at the first
all-exact checkpoint or at 5,000 steps. G5 records the first exact step per
seed; no internal tune split is used for the tiny stage.

All three seeds are reported with per-seed values and mean/standard
deviation. No best seed is selected. The primary exploratory
diagnostic uses pre-specified seed 42, fixed before the diagnostic split is
opened; seeds 43 and 44 are descriptive robustness checks.

## 11. Batching, masking, and edge cases

- Padded node positions are masked. The batch uses a common node dimension
  and an arc graph-index vector, not a concatenated segment representation.
- The segment-max reduces only observed incoming messages; the zero-
  initialized output implements the empty-neighborhood semantics.
- Unreachable nodes are not removed from training. They teach the model to
  keep visited at zero. They are handled separately in the unreachable
  false-positive metric.
- At `t = 0`, every graph has exactly one frontier node, the source.
- `T_max(g) = n_g`. The rollout does not stop at the first empty predicted
  frontier; it continues to the budget so that premature and delayed
  reach are measurable. Under monotonicity, an empty frontier implies no
  later new visits, so this is a measurement convention, not a source of
  new information.
- If `n_g < max_batch_n`, graph `g` is frozen after its budget and excluded
  from later-round metrics.
- Empty denominators are reported as `n/a`, never silently as zero.

## 12. Inference and evaluation outputs

For each graph and round, the baseline exports five distinct prediction
representations plus audit data:

- `raw_logit`: the visited logit before any threshold or correction;
- `raw_thresholded`: `1[raw_logit > 0]`, the only representation used for raw
  correctness and for G6;
- `monotonicity_corrected`: `previous_corrected OR raw_thresholded`;
- `derived_frontier`: `monotonicity_corrected AND NOT previous_corrected`;
- `auxiliary_frontier`: `1[auxiliary_frontier_logit > 0]`, a separate head
  that is never substituted for the derived frontier in rollout.

It also exports first predicted reach time per node, predicted convergence
round (first empty derived frontier), per-round correctness indicators for
both raw and corrected states, monotonicity-intervention masks and counts,
graph-level exact flags, and permutation-check tensors when selected. A
corrected prediction is never silently counted as a raw correct prediction.

Raw per-node and per-round arrays are retained so that metrics can be
recomputed without rerunning the model. Aggregate metrics alone are not
sufficient for audit.

## 13. Explicit non-goals

- No Bellman-Ford neural training in Phase 1A.
- No DFS, Dijkstra, or MST.
- No distance regression head in the primary baseline.
- No predecessor head.
- No attention, transformer, message passing over pairs of nodes, or
  global graph token.
- No positional or structural encodings beyond the source indicator and
  the explicit algorithmic state.
- No architecture search, hyperparameter sweep, or seed expansion.
- No training is authorized in the implementation task.

## 14. Known risks in the specification

1. The monotonic visited rule is a strong inductive bias. It is justified
   by BFS semantics, but it may make the learned transition look easier
   than an unconstrained model would be. It is frozen before training and
   must not be removed after seeing results.
2. The auxiliary frontier head is not used for rollout. If it diverges from
   the derived frontier, that is a diagnostic finding, not a reason to
   switch the primary output after the fact.
3. The latent GRU state remains unobservable. No oracle-conditioned result
   may be described as an oracle hidden-state result.
4. The 42,498-parameter count is analytical and must be verified at runtime
   before any training step.
5. The model may learn a shortcut from the explicit state rather than a
   depth-general transition. Phase 1A tests in-distribution learnability;
   it cannot establish depth generalization.
