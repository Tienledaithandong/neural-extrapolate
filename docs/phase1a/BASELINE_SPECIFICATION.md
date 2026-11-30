# Phase 1A Baseline Specification

Status: proposed; no model, training loop, dataset, or checkpoint exists yet.
Primary task: synchronous BFS on finite sparse graphs.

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

Let a batch contain `B` graphs. Nodes and arcs are concatenated; no dense
adjacency matrix is materialized.

| Tensor | Shape | Meaning |
|---|---|---|
| `edge_index` | `[2, E]`, int64 | row 0 source, row 1 destination; arcs offset per graph |
| `node_batch` | `[N]`, int64 | graph index for every node |
| `graph_ptr` | `[B+1]`, int64 | node offsets per graph |
| `source` | `[N]`, float32 | 1 at the source, 0 elsewhere |
| `x` | `[N, 3]`, float32 | `[visited, frontier, source]` |
| `h` | `[N, 64]`, float32 | latent node state |

`E` counts directed arcs. Undirected graphs contribute two arcs per edge.
There are no cross-graph arcs and no padding nodes. `N = graph_ptr[-1]`.

`T_max(g) = n_g`, the number of nodes in graph `g`. A batched rollout loops
`t = 1, ..., max_g n_g` and freezes graph `g` after `n_g` rounds. Metrics
are computed only for `t <= n_g`. The global loop bound is a batch
implementation detail, not an oracle depth.

## 4. Encoder

```text
x_v(0) = [ r_v(0), f_v(0), source_v ]
h_v(0) = ReLU( W_e2 ReLU( W_e1 x_v(0) + b_e1 ) + b_e2 )
```

`W_e1` is `[64, 3]`, `W_e2` is `[64, 64]`. There is no separate zero
hidden initialization; the encoded initial state is the GRU initial hidden
state.

Why encode `source` instead of hard-coding source visited forever? The
source indicator is an input feature and the monotonic rollout rule
preserves it. The model must still learn when its neighbors become
visited. Hard-coding the whole initial state at every round would remove
the transition-learning problem.

## 5. Processor

At round `t`, for every arc `(u, v)`:

```text
m_{u -> v}(t) = ReLU( W_m2 ReLU( W_m1 [h_u(t); h_v(t)] + b_m1 ) + b_m2 )
```

`W_m1` is `[64, 128]`, `W_m2` is `[64, 64]`. The final ReLU makes every
message nonnegative, so zero is a neutral value for the empty-neighborhood
case.

For each destination `v`:

```text
a_v(t) = max( 0, max_{u in N^-(v)} m_{u -> v}(t) )
```

In a batch, this is a segmented maximum over destination indices. The
implementation may use `torch.zeros(...).index_reduce_(0, dst, messages,
"amax", include_self=True)`. The initial zero implements the empty-set
value. No self-loop is added; persistence is carried by the GRU hidden
state and the explicit `r_v(t)` input.

The GRU update is

```text
input_v(t) = [ a_v(t); x_v(t) ]
h_v(t+1) = GRU( input_v(t), h_v(t) )
```

with input dimension `64 + 3 = 67` and hidden dimension 64. The same GRU
and the same message MLP are used at every round.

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
r_hat_v(t+1) = r_hat_v(t) OR ( sigmoid(logit_r,v(t+1)) >= 0.5 )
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

The first predicted reach time is

```text
tau_hat(v) = first t >= 0 with r_hat_v(t) = 1,
```
or `-1`/`never` if the node is not visited by `T_max(g) = n_g`.

## 7. Teacher forcing and oracle-state evaluation

Three modes must be kept distinct.

### 7.1 Sequence teacher forcing (`TF-sequence`)

At each round, replace the model input state with the oracle state
`x_v(t)`, but carry the model hidden state `h_v(t)` from the previous
teacher-forced round. Predict `x_v(t+1)` and compare it with the oracle.

This measures one-step output error given the correct observed state. The
hidden state is still the model latent state, not an oracle hidden state.
Reports must say `oracle-state input, latent carryover`.

### 7.2 State-reset diagnostic (`TF-reset`, not implemented in Phase 1A)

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
| Early stopping | patience 10 evaluations on internal tune graph exact (main runs); tiny stops at first all-exact checkpoint |
| Seeds | 42, 43, 44 |

Training uses `TF-sequence`. No scheduled sampling is used in Phase 1A; it
would add an unregistered curriculum variable. The loss is applied at every
round `t = 1, ..., n_g` and every node, including unreachable nodes, whose
visited/frontier targets are zero.

The 240-graph train pool is split once into 192 optimization graphs and 48
internal tune graphs; the tune split is selected by the deterministic
graph-grouped rule in the data protocol. Main-run checkpoint selection uses
internal tune graph exact first-reach accuracy, then balanced visited-state
accuracy, then lower internal tune loss. IID validation is never consulted
for early stopping, checkpoint selection, or seed selection.

Tiny-overfit runs are a learnability check, not a generalization estimate.
They are evaluated on all 12 tiny graphs every 500 steps and stop at the first
all-exact checkpoint or at 5,000 steps. G5 records the first exact step per
seed; no internal tune split is used for the tiny stage.

All three seeds are reported. The model seed used for the failure-prediction
diagnostic is selected on internal tune and recorded before the diagnostic
split is opened.

## 11. Batching, masking, and edge cases

- No padding nodes. The batch is a concatenation with explicit offsets.
- The segment-max includes the initial zero for every node, implementing
  the empty-neighborhood semantics.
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

For each graph and round, the baseline exports:

- visited probability and hard visited state;
- auxiliary frontier logit and derived frontier state;
- first predicted reach time per node;
- predicted convergence round, defined as the first empty derived frontier;
- per-round correctness indicators against the oracle;
- graph-level exact flag;
- permutation-check tensors when selected.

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
- No training in this planning task.

## 14. Known risks in the specification

1. The monotonic visited rule is a strong inductive bias. It is justified
   by BFS semantics, but it may make the learned transition look easier
   than an unconstrained model would be. It is frozen before training and
   must not be removed after seeing results.
2. The auxiliary frontier head is not used for rollout. If it diverges from
   the derived frontier, that is a diagnostic finding, not a reason to
   switch the primary output after the fact.
3. The latent GRU state remains unobservable. No teacher-forcing result may
   be described as an oracle hidden-state result.
4. The 42,498-parameter count is analytical and must be verified at runtime
   before any training step.
5. The model may learn a shortcut from the explicit state rather than a
   depth-general transition. Phase 1A tests in-distribution learnability;
   it cannot establish depth generalization.
