# Literature Review

Status: limited, non-systematic review completed 2026-11-30. Five arXiv records
were checked at metadata and abstract level. No full text was read for this
checkpoint, no venue was independently verified, and no citation is approved as
proof of a research claim.

## 1. Search record

- Sources: arXiv abstract pages, accessed 2026-11-30.
- Starting terms: neural algorithmic reasoning, graph neural network
  extrapolation, algorithmic alignment, CLRS benchmark, shortest path,
  out-of-distribution.
- Selection: five directly relevant records, chosen before writing the project
  plan.
- Status scale: verified-metadata (title, authors, date, identifier);
  verified-abstract (metadata plus abstract); verified-full (full text read).
- This review does not establish novelty. A broader search, forward/backward
  citation tracing, and full-text checks are required before any novelty claim.

## 2. Records

### R1. Neural Execution of Graph Algorithms

- Authors: Petar Velickovic, Rex Ying, Matilde Padovano, Raia Hadsell, Charles
  Blundell.
- arXiv: 1910.10593, submitted 2019-10-23.
- URL: https://arxiv.org/abs/1910.10593
- Verification: verified-abstract.
- Claim class: author claim with empirical support.

The authors train GNNs to imitate individual steps of classical graph
algorithms, including parallel BFS and Bellman-Ford, and report positive
transfer between shortest-path and reachability learning. The paper is directly
relevant to stepwise supervision and algorithm-aligned recurrence.

What it does not establish here: it does not test whether computational depth,
local transition error, or topology separately predict failures under
distribution shift, and it does not provide the decomposition this project
plans to test.

### R2. What Can Neural Networks Reason About?

- Authors: Keyulu Xu, Jingling Li, Mozhi Zhang, Simon S. Du,
  Ken-ichi Kawarabayashi, Stefanie Jegelka.
- arXiv: 1905.13211, submitted 2019-05-30.
- URL: https://arxiv.org/abs/1905.13211
- Verification: verified-abstract.
- Claim class: theoretical framework plus supporting experiments.

The paper defines algorithmic alignment and derives a sample-complexity bound
that improves with better alignment between a network's computation structure
and the target algorithm. It treats shortest paths through dynamic programming
as an example.

What it does not establish here: a sample-complexity argument is not a
prediction of which trained model fails on which graph, nor does it separate
depth, local transition error, and topology as empirical predictors.

### R3. The CLRS Algorithmic Reasoning Benchmark

- Authors: Petar Velickovic, Adria Puigdomenech Badia, David Budden, Razvan
  Pascanu, Andrea Banino, Misha Dashevskiy, Raia Hadsell, Charles Blundell.
- arXiv: 2205.15659, submitted 2022-05-31.
- URL: https://arxiv.org/abs/2205.15659
- Verification: verified-abstract.
- Claim class: benchmark and empirical baseline report.

CLRS consolidates algorithmic-reasoning tasks, including graph algorithms, and
evaluates several baselines. It is relevant because it standardizes task
specifications and exposes open challenges.

What it does not establish here: it is an evaluation benchmark, not a study of
the independent contributions of depth, local transition error, and topology to
failure. Its execution model is also not the sparse scalable model used here.

### R4. SALSA-CLRS: A Sparse and Scalable Benchmark for Algorithmic Reasoning

- Authors: Julian Minder, Florian Grotschla, Joel Mathys, Roger Wattenhofer.
- arXiv: 2309.12253, submitted 2023-09-21.
- URL: https://arxiv.org/abs/2309.12253
- Verification: verified-abstract.
- Claim class: benchmark and empirical evaluation.

SALSA-CLRS extends CLRS with sparse representations and scalability in mind,
motivated by the memory and runtime cost of fully connected execution graphs.
It is the closest benchmark-engineering reference for this repository's sparse
stance.

What it does not establish here: scalability of a benchmark is not evidence
about the causes of a particular model's extrapolation failure.

### R5. Graph neural networks extrapolate out-of-distribution for shortest paths

- Authors: Robert R. Nerem, Samantha Chen, Sanjoy Dasgupta, Yusu Wang.
- arXiv: 2503.19173, submitted 2025-03-24.
- URL: https://arxiv.org/abs/2503.19173
- Verification: verified-abstract.
- Claim class: theoretical claim plus supporting experiments.

The authors prove that GNNs trained with a sparsity-regularized loss on a small
set of shortest-path instances can exactly implement Bellman-Ford, with error
O(epsilon), and therefore extrapolate to arbitrary shortest-path instance sizes
under their conditions. Their experiments support the theory.

What it does not establish here: this is the strongest counterpoint to a simple
"depth causes failure" story. It concerns a specific architecture, loss, and
problem under stated conditions. It does not show that trained reasoners always
extrapolate, nor does it test the three-way empirical decomposition proposed
here. Any failure study must explain why its setting differs from these
conditions rather than assume failure is generic.

## 3. Synthesis

The reviewed work establishes that:

- stepwise neural execution of graph algorithms is feasible (R1);
- algorithmic alignment can improve sample complexity (R2);
- standardized and sparse benchmarks exist (R3, R4);
- shortest-path GNNs can, under specific conditions, extrapolate in theory and
  practice (R5).

It does not establish a predictive decomposition of failure into computational
depth, local transition error, and topology. This is a candidate gap for the
project, not a novelty claim. A 2026 systematic search could invalidate it.

## 4. Implications for this project

1. Do not frame the project as "GNNs cannot extrapolate." R5 is direct evidence
   against an unconditional version of that claim.
2. Measure the conditions: architecture, loss, depth distribution, topology
   family, and training range.
3. Treat local transition error as a diagnostic that may be a consequence of
   failure; teacher forcing and temporal ordering must be explicit.
4. Pre-register the decomposition and report null results.
5. Cite R1-R5 only for what their abstracts support until full texts are read.

## 5. Required before a novelty claim

- full-text verification of at least the five records above;
- a dated query log across arXiv, Semantic Scholar, and a proceedings index;
- forward and backward citation tracing from R1-R5;
- a search for failure-prediction, error-decomposition, and OOD-diagnostic work
  outside algorithmic reasoning;
- human review of the resulting gap statement.

Until then, use "candidate gap" or "question", not "first" or "novel".

## 6. Primary-source comparison for the Phase 0–M004 synthesis

**Accessed 2026-12-01.** Codex checked the relevant methods, theorem statements, and proof sections in the linked full texts. The six starting papers and the additional records below are **verified-full** for the comparisons made here. The 2026 Bonet and Najafgholizadeh–Afsharchi papers are preprints. The earlier review above records a separate 2026-11-30 abstract-only checkpoint.

This was a targeted search across arXiv, OpenReview and proceedings or author-hosted copies. Query families included algorithmic alignment and graph-size extrapolation, recurrent BFS timing and failure mechanisms, GRU/LSTM invariant inference, topology-aware GNN verification, max-aggregation rule extraction, graph satisfiability, and recurrent expressivity under different stopping rules. The review followed references from the 2026 extrapolation papers and from Bonet to the adjacent logic and verification literature. This search supports an overlap assessment and leaves priority unresolved.

### Six starting papers

| Primary paper | Question, architecture, and training | Main result, proof method, and exact domain | Relationship and limits |
|---|---|---|---|
| **Neural Execution of Graph Algorithms** — Petar Veličković, Rex Ying, Matilde Padovano, Raia Hadsell, Charles Blundell, ICLR 2020. [Full paper](https://arxiv.org/pdf/1910.10593) | Can stepwise supervision learn executions of BFS, Bellman–Ford, and Prim? Shared encode–process–decode architecture, explicit state and latent feedback, several aggregators and baselines. Headline BFS reach results were obtained jointly with Bellman–Ford supervision. Training graphs had 20 nodes. | §§2–4 and App. A compare sampled undirected families at 20, 50, and 100 nodes. At 100 nodes the max model scored 99.92% mean-step and 99.80% final-step BFS reach accuracy. App. B gives a conditional information-theoretic transfer argument. | Close empirical predecessor for max aggregation, recurrent state, hints, and larger graphs. Its pooled reach metrics differ from exact first reach for every node of a rooted graph. The learned-model result is finite-sample. |
| **Verifying Recurrent Neural Networks Using Invariant Inference** — Yuval Jacoby, Clark Barrett, Guy Katz, ATVA 2020. [Full paper](https://theory.stanford.edu/~barrett/pubs/JBK20.pdf) | Can an already given fixed-dimensional RNN be verified without temporal unrolling? The modeled recurrence has initialized memory, affine/ReLU computation, and a specified finite time bound. The verifier imposes no special training objective. | §§2.2 and 3.2–3.3, Lemma 1. An inductive predicate over the memory and timestep allows verification of a feed-forward snapshot that overapproximates the RNN query. Unsatisfiability of the snapshot implies unsatisfiability of the recurrent query. The proof is induction on time and the method can return inconclusive. | Direct prior for post-hoc induction. The guarantee uses bounded-time input/output specifications and the paper's RNN model. A sigmoid/tanh GRU and a graph family with a size-dependent rollout horizon require additional arguments. |
| **Fundamental Limits in Formal Verification of Message-Passing Neural Networks** — Marco Sälzer, Martin Lange, ICLR 2023. [Full paper](https://arxiv.org/pdf/2206.05070) | When can output reachability and adversarial robustness be decided? The supplied model has fixed finite depth, rational affine/ReLU computations and sum aggregation. The graph-classifier construction can use global aggregation. Training is outside the question. | Thms. 1–2 and §§4–5. A Diophantine-style reduction makes graph-classifier reachability undecidable over arbitrarily large finite graphs, already under the paper's degree-4 construction with expressive labels. Bounded-degree node-classifier queries with the stipulated local label and convex output constraints are decidable via finite-depth rooted tree models and feed-forward queries. | Decidability depends on architecture, input domain, and property. Round-exactness of one fixed max–GRU checkpoint with a graph-size horizon is a different decision problem. |
| **Discrete Neural Algorithmic Reasoning** — Gleb Rodionov, Liudmila Prokhorenkova, ICML 2025. [Proceedings](https://proceedings.mlr.press/v267/rodionov25a.html) · [Full paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/rodionov25a/rodionov25a.pdf) | Can architectural restrictions make learned execution verifiable? DNAR enforces predefined finite node and edge states, hard single-neighbor attention, a separate scalar pathway, and restricted scalar actions. SALSA-CLRS training uses stepwise hints with teacher forcing, with argmax transitions at inference. | §§3–5 and App. D inspect finite reachable transition and attention cases, including eight BFS attention tuples, and compare the rules to the algorithm. The any-size BFS claim concerns the verified learned rules with the modeled scalar comparisons, including the smallest-index predecessor tie convention. Finite benchmark evaluation reaches 1,600 nodes. | Prior for post-training verification of a deliberately structured neural graph reasoner. The assurance comes from coverage of cases in the constrained model. An ordinary continuous GRU requires a separate abstraction. Parent-pointer exactness measures the resulting BFS tree. First-reach scoring measures the intermediate timing. |
| **Graph neural networks extrapolate out-of-distribution for shortest paths** — Robert R. Nerem, Samantha Chen, Sanjoy Dasgupta, Yusu Wang, COLT 2026. [Proceedings](https://proceedings.mlr.press/v336/nerem26a.html) · [Full paper](https://raw.githubusercontent.com/mlresearch/v336/main/assets/nerem26a/nerem26a.pdf) | Can a shortest-path training objective identify a Bellman–Ford step computation? Min-aggregation GNN, ReLU message and update MLPs, fixed target step count `K` and at least `K` layers. Theorem uses constructed constraint graphs, a reachable-node distance loss with `ℓ₀` sparsity and global or sufficiently near-global minimization. Experiments use a practical `ℓ₁` proxy. | Thm. 3 and App. C. Witness graphs and the sparsity budget force a scalar min recurrence and constrain its coefficients. Exact optima implement `K`-step Bellman–Ford. Near-optima give multiplicative early-distance error bounds on the admissible undirected nonnegative-weight graphs with zero self-loops and prescribed finite source/sentinel initialization. The size can vary, while `K` stays fixed. | Direct prior for provable size extrapolation from special objectives. Unit weights connect the distance problem to bounded-round BFS. A theorem about an unconstrained loss, different aggregator, or indefinitely repeated GRU would need a new argument. |
| **Which Algorithms Can Graph Neural Networks Learn?** — Solveig Wittig, Antonis Vasileiou, Robert R. Nerem, Timo Stoll, Floris Geerts, Yusu Wang, Christopher Morris, ICML 2026. [Proceedings](https://proceedings.mlr.press/v306/wittig26a.html) · [Full paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wittig26a/wittig26a.pdf) | When is small-instance training sufficient for uniform approximation? The general framework uses fixed-depth Lipschitz classes, suitable finite covers on bounded feature domains, hypothesis/target certificates and regularized loss. The marked-source Bellman–Ford specialization uses a scalar min-aggregation channel, `K+1` engineered path examples, and a weighted differentiable `ℓ₁` objective at sufficiently low loss. | Thms. 2–4, formal App. Thms. 9, 16, 83 and 107. Covering/locality arguments extend small-instance approximation to arbitrary graph sizes. In the specialization, paths and weight constraints control the learned recurrence to bound the fixed-`K` output error. Prop. 5 analyzes indistinguishability in specific anonymous settings, with source individualization changing the SSSP expressivity setting. | Strong prior for the original size-uniform objective under stated conditions. The result is conditional on data, loss and hypothesis class, with a fixed theorem horizon. The repeated-block empirical illustration provides finite evidence. |

### Additional primary work

| Primary paper | Question, architecture, and training | Results, proof method, guarantee domain, and relevance |
|---|---|---|
| **Learning to Execute Graph Algorithms Exactly with Graph Neural Networks** — Muhammad Fetrat Qharabagh, Artur Back De Luca, George Giapitzakis, Kimon Fountoulakis, ICML 2026. [Proceedings](https://proceedings.mlr.press/v306/fetrat-qharabagh26a.html) · [Full author text](https://arxiv.org/html/2601.23207v2#S6) | Can training local instructions yield exact execution? Separately trained MLPs implement instruction components in a bespoke distributed engine, using encoded IDs, bounded degree and finite-precision input domains. | §6, Thm. 6.2 and its supporting learnability result. The NTK argument supplies success with arbitrarily high training probability in the infinite-width regime. A Heaviside correction and induction through the local instruction schedule give exact BFS simulation on the covered connected graphs, with the size bound 2^ℓ − 1 at ℓ-bit variable precision for the global identifiers and the specified degree bound. One algorithm round can span multiple model micro-iterations. This directly covers exact learnability of BFS under a designed execution model and training regime. |
| **What Can Neural Networks Reason About?** — Keyulu Xu, Jingling Li, Mozhi Zhang, Simon S. Du, Ken-ichi Kawarabayashi, Stefanie Jegelka, ICLR 2020. [Full paper](https://arxiv.org/pdf/1905.13211) | How does architectural alignment affect sample complexity? Modular networks, including GNNs aligned to dynamic programming. Theorem training uses sequential module learning with auxiliary labels, stability and Lipschitz assumptions. | Thms. 3.5–3.6 and App. D control module approximation and propagate its errors to a distributional learning bound over bounded-size inputs. End-to-end experiments are supporting evidence. Alignment and shortest paths predate this project. A PAC bound and a verified predicate for a specified trained checkpoint are distinct claims. |
| **SALSA-CLRS: A Sparse and Scalable Benchmark for Algorithmic Reasoning** — Julian Minder, Florian Grötschla, Joël Mathys, Roger Wattenhofer, LoG 2023 extended-abstract version. [Full arXiv v2](https://arxiv.org/pdf/2309.12253v2) | How do sparse distributed processors extrapolate across graph families and size? Sparse graph benchmarks with GIN-based, RecGNN and pointer-graph processors, training on small graphs and finite larger test sets up to 1,600 nodes. | §§2–4 and the benchmark appendices define graph and node accuracy and compare processors empirically. No theorem certifies the trained BFS baselines. Prior for sparse multi-family size stress and whole-graph scoring. Matching final parent pointers differs from matching BFS timings. |
| **Fitting Every Hint Is Not Enough: Premature Floods in Recurrent Algorithmic Reasoners** — Amin Najafgholizadeh, Mohsen Afsharchi, arXiv:2610.14982, 2026 preprint. [Full text](https://arxiv.org/html/2610.14982v1) | Can exact training hints still yield early reach errors? BFS with a GRU reading degree and neighborhood aggregates, carried state and hard running reach feedback. The main BPTT comparison uses 23 seeds and the examined pool contains 6,000 small graphs. Comparisons use full and truncated backpropagation, input variants, and trained SALSA-CLRS processors. | §§3–4.7 and §6 document early reach errors in selected deep and dense cases, including 6/23 seeds in the main BPTT GRU comparison. Input clamps and state resets/transplants help distinguish a degree-driven hidden-state route from fixed-onset floods found in some degree-free baselines. These are sample- and intervention-specific empirical findings. They preclude a broad novelty claim about diagnosing depth, topology, or latent feedback in BFS, and they leave the effect on these exact checkpoints open. |
| **Scalable Polyhedral Verification of Recurrent Neural Networks** — Wonryong Ryou, Jiayu Chen, Mislav Balunović, Gagandeep Singh, Andrei Dan, Martin Vechev, CAV 2021. [Full paper](https://arxiv.org/pdf/2005.13300) | Can a verifier certify trained recurrent classifiers at useful scale? PROVER primarily models LSTMs. Verification uses a given model and specified input perturbations, with no special training requirement for the verification logic. | §§4–5 and Thm. 1 use polyhedral transformers, sampled LP candidate planes and analytic extrema checks via Fermat's theorem, with a refinement step for the propagated abstractions. Thm. 1 addresses asymptotic quality of the sampled plane. The verified property is robustness for specified finite signals and perturbation sets. This is prior for nonlinear recurrence enclosures, with a different input and temporal domain from graph-size-uniform BFS. |
| **Verification of Recurrent Neural Networks for Cognitive Tasks via Reachability Analysis** — Hongce Zhang, Maxwell Shinn, Aarti Gupta, Arie Gurfinkel, Nham Le, Nina Narodytska, ECAI 2020. [Full author text](https://hongcezh.people.ust.hk/publication/ecai20/ecai20.pdf) | Can a given cognitive-task RNN meet a safety specification? A fixed-dimensional ReLU recurrence with input constraints that differ by task phase. The model is trained for the task before the analysis. | §§2, 6.3 and 7 check polytope initiation, inductiveness and safety, including self-containment under a fixed input mode, alongside reachability and refinement. Polytope refinement or a failed join can be inconclusive. The reported task unfolds for 110 steps. Mode-conditioned post-hoc recurrence certificates are already an established idea, while the graph-induced modes and quantified topology are additional obligations here. |
| **Scalable Verification of GNN-Based Job Schedulers** — Haoze Wu, Clark Barrett, Mahmood Sharif, Nina Narodytska, Gagandeep Singh, OOPSLA 2022. [Full paper](https://arxiv.org/pdf/2203.03153) | Can given GNN scheduling policies be checked over sequences of decisions? The case study supplies the trained Decima policy and a scheduler transition model. Verification imposes no new training objective. | §§3, 5–6, Thms. 4.6 and 6.2. Embedding abstraction, refinement and solver queries overapproximate possible actions. Induction on finite traces and proof transfer across unchanged DAG components underpin the multi-step result. The query fixes an initial topology and a trace specification. This is direct prior for post-hoc multi-step verification of a trained GNN, with parameterized graph structures and persistent neural state outside the result. |
| **Trace Partitioning in Abstract Interpretation Based Static Analyzers** — Laurent Mauborgne, Xavier Rival, ESOP 2005. [Full paper](https://www.di.ens.fr/~mauborgn/publi/esop05.pdf) | How can static analysis preserve distinctions lost when different executions are joined? General transition systems, partitions of traces, and abstract stores. No neural architecture or training. | §§2–4 define the partitioned semantic domain and sound abstract operations by relating partitions to the underlying trace semantics. The Astrée examples illustrate a precision–cost tradeoff. Keeping a receiver hidden state coupled to its neighbor context is a domain-specific use of an established idea. A finite FP64 implementation would still need a proved encloser. |
| **Compositional Inductive Invariant Based Verification of Neural Network Controlled Systems** — Yewen Zhou, Stavros Tripakis, NFM 2024. [Full paper](https://arxiv.org/pdf/2312.10842) | Can the inductiveness of a supplied safety invariant be checked compositionally? Feed-forward neural controller within a transition system. The checking approach starts after learning. | §§3.1–3.4, Thms. 1–3. Factor the induction step through a bridge predicate and split the state domain to preserve input/output correlations. Soundness follows by implication and existential completeness allows the full controller predicate as a bridge. Finding a practical bridge and obtaining termination remain separate questions. The method provides direct prior for conditioning to retain correlations. The transition model here adds a parameterized BFS graph family. |
| **Bridging Max Graph Neural Networks and Datalog with Negation** — David J. Tena Cucala, Bernardo Cuenca Grau, KR 2024. [Full paper](https://pure.royalholloway.ac.uk/ws/portalfiles/portal/62640442/main.pdf) | Can one extract equivalent rules after training? Finite-depth max GNNs on relational datasets with finite input features and thresholded outputs, including nonmonotone transformations. Knowledge-graph runs train these models on finite benchmark data. | §§3–5, Lemmas 2 and 6 and Thm. 7 enumerate finite layer values and compile their conditions to Datalog with negation-as-failure, with equivalence on the defined relational datasets. The monotone special case admits positive rules and unfolding. Fact-specific explanations mitigate full-program blow-up. Broad post-training verification or extraction for max GNNs already has precedent, with the recurrent horizon and GRU interactions left outside this result. |
| **Complete Local Reasoning About Parameterized Programs Over Topologies** — Ruotong Cheng, Azadeh Farzan, CAV 2026. [Full author text](https://arxiv.org/pdf/2605.15143) | When do finitely many local proofs establish safety for a topology-parameterized program? Infinite-state concurrent agents with topology-defined communication and interleaving steps. No training. | §§3–6, Thms. 4.1–4.2 and 6.1 reduce checking a width-k Ashcroft assertion to a topology basis of rank k+1, with a constrained Horn clause formulation for synthesis in that template. The proof embeds a violating tuple and its acting node into a basis structure. This is close prior for finite local obligations over unbounded graph families. Its conditions and single-actor step differ from synchronous snapshot updates and from a cutoff for actual time-of-reach discrepancies. |
| **Logical Characterizations of Recurrent Graph Neural Networks with Reals and Floats** — Veeti Ahvonen, Damian Heiman, Antti Kuusisto, Carsten Lutz, NeurIPS 2024. [Full paper](https://papers.nips.cc/paper_files/paper/2024/file/bca7a9a0dd85e2a68420e5cae27eccfb-Paper-Conference.pdf) | Which vertex properties can recurrent GNNs express when a designated state signals acceptance? Abstract real or floating-point aggregate–combine models. Training is outside the question. | Thms. 3.2, 3.4 and 4.3 translate via counting message-passing automata and modal types. Under their arithmetic assumptions, floats match graded modal substitution calculus and reals match infinitary graded modal logic. The two coincide relative to MSO-definable properties via tree-automata reasoning. These are class-level expressivity results under the specified stopping and arithmetic semantics. A uniform FP32 enclosure for a GRU implementation requires numerical verification. |
| **Repetition Makes Perfect: Recurrent Graph Neural Networks Match Message-Passing Limit** — Eran Rosenbluth, Martin Grohe, AAAI 2026. [Full author text](https://arxiv.org/pdf/2505.00291) | How far does a uniform recurrent sum-GNN extend beyond fixed-depth MPNNs? Rational parameters and computation with potentially growing bit-length, ReLU, explicit graph size/feature-length inputs and a completion bit. The proof constructs the networks. | Def. 4.1 and Thm. 4.2 simulate computation on encodings of message-passing colors to characterize computable invariant vertex transformations, with polynomial overhead. Existence is for that arithmetic and termination model. This gives a sharp expressivity comparison point but implies neither a fixed-width FP32 result nor a certificate for round-exact BFS. |
| **Recurrent Graph Neural Networks with Set-Based Aggregation** — Blai Bonet, arXiv:2609.15932, 2026 preprint. [Full text](https://arxiv.org/html/2609.15932v1) | When can one compile a converging tied set-aggregation GNN into logic and back? The concrete model uses atomic types, affine combinations, max/min-type set operators and componentwise activations. Examples are constructed and round-tripped. | Thms. 11–12 give sufficient weight conditions. Thm. 14 compiles regular finite-vocabulary nets with an admissible, ordered quotient into inflationary fixed-point logic. Thms. 15–16 give effective equivalence for Ratchet nets with a Boolean closure of modal reachability and safety. The proof goes through neighborhood types and a finite quotient game. Its guarantee is the limit vertex query on finite graphs under the stated conditions. Testing ordinary trained networks is identified as open in the paper. This is the closest formal overlap and sharply narrows any claim about recovering symbolic rules from recurrent max-GNN weights. |

The synthesis and proposed questions use the domains above as written. The review does not certify a priority claim.
