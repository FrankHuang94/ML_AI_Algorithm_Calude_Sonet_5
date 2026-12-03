# Mixture of Experts

Mixture of Experts (MoE) is an architectural pattern that decouples a model's total parameter count from the compute cost of processing a single token — letting a model have far more parameters than it actually uses for any given input. It's the second major deviation (after RoPE-style positional encoding) that most frontier LLMs have made from the original 2017 Transformer, and understanding it requires the Transformer background from [transformer-architecture.md](transformer-architecture.md).

## The motivation: decoupling parameters from compute

**The problem.** In a standard ("dense") Transformer, every parameter is used to process every token — doubling the model's parameter count roughly doubles the compute (measured in floating-point operations, or FLOPs) required to process each token, both during training and at inference. This is a rigid coupling: you can't get "more knowledge capacity" without also paying "more compute per token," even though intuitively, a lot of what a very large model "knows" might only be relevant to a small fraction of its inputs (specialized facts, specific languages, particular domains).

**The MoE idea.** Replace a single, dense feedforward sub-layer within a Transformer block (see [transformer-architecture.md](transformer-architecture.md)) with many parallel feedforward sub-networks — called **experts** — plus a small **router** (or "gate") network that, for each token, selects only a small subset of the experts (commonly 1-2 out of dozens or more) to actually process that token. The rest of the experts are skipped entirely for that token, so their parameters exist (contributing to total model size and memory footprint) but contribute no compute cost for that particular token.

Walkthrough with a concrete illustration: imagine a model with 8 experts per MoE layer, each the same size as a normal feedforward sub-layer, but the router only activates 2 experts per token. Total parameter count for that layer is roughly 8× a dense layer's, but the compute cost per token is only roughly 2× — you get a model with much greater total capacity ("knowledge" spread across many experts) without a proportional increase in the compute needed to process each token. This is the core value proposition of MoE: more parameters (and, empirically, often better quality) at a compute cost much closer to that of a smaller dense model.

## Routing mechanisms: top-k gating

**Core mechanism.** The router is typically a simple linear layer that takes a token's hidden representation and produces a score for each expert; a softmax (or a simpler normalization) converts these into weights, and only the top-k highest-scoring experts are actually run, with their outputs combined (weighted by their router scores) into the layer's final output for that token.

```
scores = x · W_router
top_k_experts, weights = TopK(softmax(scores), k)
output = Σ_{i in top_k_experts} weights_i · Expert_i(x)
```

```mermaid
flowchart TD
    T["Token representation x"] --> R{Router<br/>scores all experts}
    R -->|"0.71 (top-2)"| E2["Expert 2 ✓ runs"]
    R -->|"0.22 (top-2)"| E5["Expert 5 ✓ runs"]
    R -.->|"0.03 (skip)"| E1["Expert 1 ✗ idle"]
    R -.->|"0.02 (skip)"| E3["Expert 3 ✗ idle"]
    R -.->|"0.02 (skip)"| E8["Expert 8 ✗ idle"]
    E2 -->|"× 0.71"| S[Weighted sum = output]
    E5 -->|"× 0.22"| S
```

Walkthrough: for each token, the router effectively asks "which of my experts are most relevant to this specific input?" and only pays the compute cost of running those (the solid arrows above — say experts 2 and 5); the rest sit idle for this token (dashed arrows). Because this decision is made per-token (not per-sequence or per-batch), different tokens in the same sequence can be routed to entirely different experts — a natural fit for the intuition that different kinds of content (say, code vs. prose, or different languages) might benefit from specialized sub-networks. The crucial accounting: with 8 experts and top-2 routing, the model has ~8× the parameters of a single-expert layer but only pays ~2× the per-token compute, because 6 of the 8 experts are skipped for any given token. That gap between "parameters you have" and "compute you pay per token" is the entire reason MoE exists.

## Load balancing losses

**The problem this solves.** Left unconstrained, a router trained purely to minimize the model's main loss can easily collapse into using only a small handful of "favorite" experts for almost everything, leaving most experts chronically under-trained and wasting the whole point of having many experts in the first place — a classic rich-get-richer dynamic, since an expert that's used more gets more gradient signal and becomes even more attractive to the router.

**Core mechanism.** An auxiliary **load balancing loss** is added to the training objective, penalizing the router for sending too many tokens to too few experts — typically formulated to encourage the fraction of tokens routed to each expert to be roughly equal across a batch. This loss is added to (not replacing) the main task loss, with a small weighting coefficient, so it nudges routing behavior toward balance without dominating the model's primary training signal.

**Why it mattered.** Without load balancing, MoE training is empirically unstable and prone to exactly the expert-collapse failure mode described above; load balancing losses are a near-universal component of practical MoE training recipes.

### Auxiliary-loss-free load balancing (bias-based)

**The problem with the auxiliary loss.** A load-balancing loss works, but it has a built-in conflict: its gradient flows into the same router weights as the main loss, so the model is constantly being pushed toward routing choices that are *balanced* rather than *best*. Set its weight too low and experts collapse; set it too high and quality suffers. Tuning that coefficient is a known pain point.

**Origin.** Wang et al. (DeepSeek), "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts" (2024); adopted at scale in DeepSeek-V3 (December 2024).

**Core mechanism.** Give each expert i a bias bᵢ that is added to its router score *only when choosing which top-k experts to use* — not when weighting their outputs:

```
selected  = TopK( scoreᵢ + bᵢ , k )                 (bias affects WHO is picked)
output    = Σ_{i in selected} gateᵢ(scoreᵢ) · Expert_i(x)   (bias does NOT affect HOW MUCH)
after each training step, for every expert i:
    if expert i received more than its fair share of tokens:  bᵢ ← bᵢ − γ
    if it received less:                                     bᵢ ← bᵢ + γ
```

Walkthrough: the biases are not learned by gradient descent at all — they are adjusted by a simple feedback rule, with γ a small fixed step. A useful intuition is surge pricing: an overloaded expert gets a small "price increase" (its bias goes down), so marginal tokens that were nearly indifferent between it and another expert drift to the less busy one; an idle expert gets a "discount." Because the bias only affects *selection*, and is never part of the loss, the main training objective is left undistorted — the router is still trained purely to make good predictions, and balance is enforced by a separate controller on the side. DeepSeek reported better quality than with a conventional auxiliary loss at matched balance (DeepSeek-V3 still keeps a very small complementary balance term as a safeguard, according to its technical report).

**Current status.** Influential and widely discussed since DeepSeek-V3 made it part of a frontier-scale recipe; it has not entirely displaced auxiliary losses — DeepSeek-V3 itself pairs the bias controller with a tiny auxiliary term, and conventional auxiliary losses remain common elsewhere.

## Switch Transformer

**Origin.** Fedus, Zoph, Shazeer (Google), "Switch Transformer: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity" (2021), building on earlier sparsely-gated MoE work for LSTMs (Shazeer et al., 2017).

**Core contribution.** Switch Transformer simplified routing to the extreme: top-1 routing (each token goes to exactly one expert, rather than a blend of several), which the authors showed could still train stably (with appropriate load balancing and other stabilization tricks) while being simpler and more compute-efficient than the top-2-or-more routing common in earlier MoE work. This simplification was a key step in making MoE practical at very large scale.

**Why it mattered.** Switch Transformer demonstrated that MoE architectures could scale to previously unprecedented total parameter counts (into the trillions, at the time a striking figure) while keeping per-token compute costs manageable, directly validating the MoE approach as a viable path to larger models without proportionally larger compute budgets.

## GShard

**Origin.** Lepikhin et al. (Google), "GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding" (2020).

**Core contribution.** GShard's main contribution was less about the routing algorithm itself and more about the distributed-systems engineering needed to actually train MoE models at scale: automatically sharding (splitting) different experts across many accelerator devices, and efficiently routing tokens to whichever device holds their assigned expert — solving the practical problem that with enough experts, no single accelerator can hold them all.

**Why it mattered.** GShard's sharding techniques are foundational infrastructure underlying essentially all large-scale MoE training since, connecting directly to the distributed training techniques in [distributed-training.md](../05-training-methodology/distributed-training.md).

## Mixtral

**Origin.** Mistral AI, "Mixtral of Experts" (2024, following an initial open-weight release in late 2023).

**Core contribution.** Mixtral was a prominent, widely-used open-weight demonstration that MoE architectures (specifically, top-2 routing among 8 experts per layer in the original Mixtral 8x7B) could achieve strong performance relative to their active-compute cost, making the accuracy-per-inference-FLOP benefits of MoE tangible and reproducible outside the largest closed labs.

**Why it mattered.** Mixtral's open release meaningfully broadened practical, hands-on understanding and adoption of MoE architectures across the wider research and open-source community, beyond the handful of large labs that had published MoE research earlier.

### Fine-grained and shared experts (the 2024+ refinement)

More recent open-weight MoE models (the DeepSeek-MoE line being a widely-cited example) refined the basic design in two ways worth knowing for a current picture. First, **fine-grained experts**: instead of a few large experts, use many *smaller* ones and route to more of them per token (e.g., 8-of-64 rather than 2-of-8). The reasoning is combinatorial — with more, smaller experts, the number of possible expert *combinations* a token can be routed to grows enormously, giving the model finer-grained specialization for the same active parameter count. Second, **shared experts**: designate one or a few experts that *every* token always goes through, in addition to its routed experts. The shared expert absorbs the common, general-purpose computation every token needs (so the routed experts don't each have to redundantly relearn it), letting them specialize more cleanly. This fine-grained-plus-shared pattern has become a common template for high-efficiency MoE designs as of late 2026, and is a good example of the incremental architectural refinement the field has continued to do on top of the basic Switch/Mixtral idea. At the far end of the fine-grained spectrum, Kimi K3 (Moonshot AI, open weights July 2026) has 896 experts per MoE layer and routes each token to 16 of them plus 2 shared experts.

## The 2025-2026 trend: larger totals, ultra-sparse activation

The most visible MoE trend of 2025-2026 is that the *total* parameter count of open-weight frontier MoE models kept rising while the number of *active* parameters per token stayed roughly flat — so the **active ratio** (active ÷ total) fell to a few percent. Designs at this end of the range are often called **ultra-sparse** MoE.

| Model | Released | Total params | Active params / token | Active ratio (approx.) |
|---|---|---|---|---|
| Mixtral 8x7B (for scale) | 2023 | ~47B | ~13B | ~28% |
| DeepSeek-V3 | Dec 2024 | 671B | 37B | ~5.5% |
| Kimi K2 (Moonshot) | Jul 2025 | ~1T | 32B | ~3.2% |
| Qwen3.5-397B-A17B | early 2026 | 397B | 17B | ~4.3% |
| DeepSeek-V4-Flash (reported) | Apr 2026 | 284B | 13B | ~4.6% |
| DeepSeek-V4-Pro (reported) | Apr 2026 | 1.6T | 49B | ~3.1% |
| Nemotron 3 Ultra (NVIDIA) | Jun 2026 | 550B | 55B | ~10% |
| Kimi K3 (Moonshot) | Jul 2026 | 2.8T | 104B | ~3.7% |
| Qwen4-Max (reported; API-only) | Nov 2026 | 2.4T | 71B | ~3.0% |

Walkthrough: in the "AxxB" naming convention, Qwen3.5-397B-A17B means 397B total, 17B **a**ctive. The ratio column is simple division of the two reported numbers. What the table says, concretely: a token processed by DeepSeek-V4-Pro touches roughly the same amount of weight as a mid-sized dense model, while the model as a whole stores more than thirty times that. Kimi K3, widely described as the largest open-weight model at its July 2026 release, stores about 27 times what it activates per token; Qwen4-Max is a similar-scale datapoint, but it is API-only, so its figures cannot be checked against released weights. Not every 2026 design goes to the extreme: Nemotron 3 Ultra activates about a tenth of its parameters.

**What made ultra-sparsity workable.** Several of the pieces above and elsewhere in the repository compound: fine-grained plus shared experts (more, smaller experts make very low active ratios still expressive); better load balancing (bias-based balancing keeps hundreds of experts busy without fighting the main loss); training-stability work at trillion-parameter scale (e.g., the MuonClip optimizer used for Kimi K2 — see [optimization-algorithms.md](../01-foundations/optimization-algorithms.md)); and low-precision formats that make the huge memory footprint affordable (FP8 training in DeepSeek-V3; OpenAI's gpt-oss models shipped their MoE weights natively in the 4-bit MXFP4 format — see [quantization.md](../06-inference-optimization/quantization.md)). Ultra-sparse MoE is also frequently paired with hybrid attention (Qwen3-Next and Qwen3.5 combine it with Gated DeltaNet layers — see [state-space-models.md](state-space-models.md)), so that both the feedforward and the sequence-mixing halves of each block are cheap per token. (DeepSeek-V3 also introduced a Multi-Token Prediction training objective whose extra head doubles as a speculative-decoding draft; that is not MoE-specific and is covered in [speculative-decoding.md](../06-inference-optimization/speculative-decoding.md).)

**What it doesn't change.** The memory problem gets *worse*, not better: a 1.6T-parameter model must still be stored somewhere, even if only 49B parameters do work on each token, which pushes deployment toward many-GPU serving, expert parallelism, and aggressive quantization. And the reported numbers come from the developers' own technical reports — the comparisons are about design trend, not a ranking of quality.

### LatentMoE: experts in a smaller latent space

**The problem.** Fine-grained MoE wants many small experts, but in a standard design every expert still reads and writes vectors at the model's full width d: its weight matrices are sized by d, and when experts live on other GPUs (expert parallelism), each token's full-width vector is shipped to them and back. Those per-expert costs cap how many experts fit in a given inference budget.

**The mechanism.** **LatentMoE**, used for the sparse layers of NVIDIA's Nemotron 3 Ultra (technical report June 2026), first projects each token's hidden vector down into a smaller latent space, does the routing and expert computation there, and projects the result back up:

```
z        = x · W_down                               (width d → ℓ, with ℓ < d; shared by all experts)
selected = TopK( router scores, k )
y        = Σ_{i in selected} gateᵢ · Expert_i(z)    (each expert works at width ℓ, so it is smaller)
output   = y · W_up                                 (width ℓ → d)
```

Walkthrough: an expert's weight matrices scale with the width of the vectors it processes, so shrinking that width from d to ℓ shrinks every expert, and because tokens are projected *before* routing, the vectors sent to experts on other devices shrink too. The savings are spent on more, smaller experts at the same inference cost. The price is two extra shared projections and a narrower channel into the experts. Kimi K3's model card describes a similar down-projected expert design. How much quality the bottleneck costs versus what the extra experts buy is, so far, documented mainly by the developers themselves.

### Conditional memory: Engram, a second axis of sparsity

**The idea.** MoE is *conditional computation*: each token runs only a few of many experts. DeepSeek-AI and Peking University ("Conditional Memory via Scalable Lookup," January 2026) add a complementary axis, **conditional memory**: a very large table of learned embeddings for **N-grams** (short runs of consecutive tokens) that the model *looks up* rather than computes.

**Mechanism (schematic).** At each position, hash the last few tokens to an index into the table — an O(1) operation, like a hash-map lookup, however large the table is — fetch the stored vector, and mix it into the hidden state through a **contextual gate**: a learned gate, computed from the current hidden state, that decides how much of the retrieved vector to use (so an irrelevant entry, e.g., one hit by a hash collision, can be suppressed). The paper adds multi-head hashing (several independent hash functions, to soften collisions) and tokenizer compression.

```
e = Table[ hash(last N tokens) ]      (O(1) lookup, however large the table)
g = σ( gate(h, e) )                   (contextual gate: is this memory relevant here?)
h = h + g ⊙ e                         (mix the retrieved memory into the hidden state; projections omitted)
```

**Evidence (authors' results).** Under matched parameter and compute budgets, Engram-27B beat MoE baselines on knowledge, reasoning, code and math benchmarks. The authors also report a **U-shaped** scaling law for splitting capacity between MoE experts (compute) and the Engram table (memory): putting everything into either one does worse than a mix in between. And because the lookup indices depend only on the input tokens — not on hidden states computed along the way — they are deterministic and known before the layer runs, so a 100B-parameter table can be offloaded to host (CPU) memory with under 3% overhead (reported). That is a different answer to the memory problem described above: the bulk of these parameters need not sit in GPU memory at all.

**Status.** Research-stage, with code released. A possible first production signal: Alibaba says its API-only **Qwen4-Max** (released around November 16, 2026, reported; 2.4T total / 71B active) uses a new Qwen4 architecture that upgrades attention, residual connections and embeddings, and secondary sources mention roughly 328B parameters of "N-gram embeddings" — unverified, but consistent with the Engram idea.

### A wrinkle for RL fine-tuning

Reinforcement-learning fine-tuning of MoE models turned out to be less stable than for dense models — one reported reason being that small weight updates can change which experts a token is routed to, which makes GRPO-style per-token importance ratios noisy; Qwen's GSPO (2025) addresses this by computing the importance ratio and clipping at the level of the whole sequence instead (see [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md)).

## Current frontier usage patterns

As of late 2026, MoE architectures are used by multiple frontier labs for their largest general-purpose models, and every leading open-weight frontier release discussed above (DeepSeek, Kimi, Qwen, gpt-oss, NVIDIA's Nemotron 3 Ultra) is an MoE; closed frontier models' architectures are mostly undisclosed, so their share is not publicly known. The accuracy-per-compute benefits of sparsity become increasingly attractive as target model scale grows, since MoE offers a way to keep growing total capacity without a proportional growth in the (very expensive, at frontier scale) compute needed to serve every token. That said, MoE is not a universal default: dense models remain common for smaller-scale and latency-sensitive deployments, since MoE introduces real additional complexity — the routing/load-balancing machinery, the distributed-systems complexity of sharding experts across devices (see [distributed-training.md](../05-training-methodology/distributed-training.md)), and a memory footprint (all experts must be loadable, even though only a few run per token) that doesn't shrink just because per-token compute does, which matters for serving cost (see [serving-and-batching.md](../06-inference-optimization/serving-and-batching.md)).

## Strengths & limitations

- Strengths: substantially better accuracy-per-compute-FLOP at very large scale; total model "knowledge capacity" can grow largely independent of per-token inference cost; empirically effective at frontier scale across multiple labs' publicly known architectures, now down to active ratios of a few percent.
- Limitations: full model memory footprint stays large (all experts must be resident somewhere, even if unused per-token), which matters for deployment cost even when compute cost is favorable — and ultra-sparse designs make this gap wider; training is less stable and more complex than dense models (routing collapse, load balancing tuning), and RL fine-tuning has its own MoE-specific instabilities; distributed serving/training infrastructure is meaningfully more complex than for dense models; routing decisions are somewhat opaque/hard to interpret.

## Comparison table

| System | Year | Key Innovation | Still Relevant (2026)? |
|---|---|---|---|
| Sparsely-gated MoE (LSTM-based) | 2017 | Original top-k expert routing concept | Historical — superseded by Transformer MoE |
| GShard | 2020 | Automatic expert sharding across devices | Yes — foundational distributed-training technique |
| Switch Transformer | 2021 | Simplified top-1 routing, trillion-parameter scale | Yes — routing-simplicity lineage still influential |
| Mixtral | 2023-2024 | Strong open-weight top-2 MoE demonstration | Yes — widely used/referenced open-weight MoE |
| DeepSeek-MoE / DeepSeek-V3 | 2024 | Fine-grained + shared experts; auxiliary-loss-free (bias-based) balancing | Yes — template for many 2025-26 open-weight MoEs |
| Kimi K2 | 2025 | ~1T total / 32B active; trained with MuonClip | Yes — trillion-scale ultra-sparse MoE |
| Qwen3-Next / Qwen3.5 | 2025-2026 | Ultra-sparse MoE combined with Gated DeltaNet hybrid attention | Yes — flagship open-weight line |
| DeepSeek-V4 (reported) | 2026 | 1.6T / 49B (Pro) and 284B / 13B (Flash) | Yes — large-scale 2026 datapoint |
| Engram (conditional memory) | 2026 | Hashed N-gram embedding lookup as a second sparsity axis alongside MoE | Research — production use unconfirmed |
| Nemotron 3 Ultra (LatentMoE) | 2026 | 550B / 55B; experts run in a down-projected latent space; hybrid Mamba-Attention | Yes — open-weight LatentMoE datapoint |
| Kimi K3 | 2026 | 2.8T / 104B; 896 experts (16 routed + 2 shared); down-projected experts | Yes — largest open-weight model at its July 2026 release |

## Relationship to other algorithms

- MoE replaces the dense feedforward sub-layer inside a Transformer block — see [transformer-architecture.md](transformer-architecture.md) for that block's full structure.
- Expert sharding across devices is a specific application of the model/tensor parallelism techniques covered in [distributed-training.md](../05-training-methodology/distributed-training.md).
- Bias-based load balancing, MuonClip (see [optimization-algorithms.md](../01-foundations/optimization-algorithms.md)), and GSPO for RL (see [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md)) are all, in part, responses to MoE-specific training instability.
- Ultra-sparse MoE is frequently paired with hybrid linear-attention or Mamba layers (Qwen3.5, Kimi K3, Nemotron 3 Ultra) — see [state-space-models.md](state-space-models.md).
- LatentMoE and Engram's host-memory offloading both target the cost of serving very large sparse models, the same cost that [quantization.md](../06-inference-optimization/quantization.md) and [serving-and-batching.md](../06-inference-optimization/serving-and-batching.md) address from the deployment side.
- MoE's memory-footprint-vs-compute tradeoff is directly relevant to [serving-and-batching.md](../06-inference-optimization/serving-and-batching.md) and [quantization.md](../06-inference-optimization/quantization.md), both of which address the cost of deploying very large models.

## Sources

- Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer" (2017)
- Lepikhin et al., "GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding" (2020)
- Fedus, Zoph, Shazeer, "Switch Transformer: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity" (2021)
- Mistral AI, "Mixtral of Experts" (2024)
- Dai et al. (DeepSeek), "DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models" (2024) [fine-grained + shared experts]
- Wang et al. (DeepSeek), "Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts" (2024)
- DeepSeek-AI, "DeepSeek-V3 Technical Report" (December 2024) [671B/37B; bias-based balancing; MTP; FP8]
- Moonshot AI, Kimi K2 technical report (2025) [~1T/32B; MuonClip]
- Qwen Team, Qwen3-Next (September 2025) and Qwen3.5 (early 2026) releases [ultra-sparse MoE; Qwen3.5-397B-A17B as reported]
- OpenAI, gpt-oss model card (August 2025) [MoE weights in MXFP4]
- DeepSeek-AI, DeepSeek-V4 technical report (April 2026, reported) [V4-Pro 1.6T/49B; V4-Flash 284B/13B]
- Zheng et al. (Qwen), "Group Sequence Policy Optimization" (2025) [GSPO]
- DeepSeek-AI & Peking University, "Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models" (arXiv 2601.07372, January 2026; code: github.com/deepseek-ai/Engram) [Engram; U-shaped compute/memory allocation; host-memory offloading figure reported]
- NVIDIA, Nemotron 3 Ultra technical report (June 2026) [550B/55B; LatentMoE]
- Moonshot AI, Kimi K3 model card (GitHub MoonshotAI/Kimi-K3, July 2026) [2.8T/104B; 896 experts, 16 routed + 2 shared; down-projected experts]
- Alibaba, Qwen4-Max release (November 2026, reported by trade press) [2.4T/71B; API-only; "N-gram embedding" figure from secondary sources, unverified]
