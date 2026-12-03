# Transformer Architecture

This is the cornerstone file of the repository. Nearly every large model discussed elsewhere — every LLM in [rlhf-and-alignment.md](../05-training-methodology/rlhf-and-alignment.md), every generative model in [04-generative-models](../04-generative-models/) that touches text or increasingly images/video/audio, and most of the inference-optimization techniques in [06-inference-optimization](../06-inference-optimization/) — is a Transformer or a direct adaptation of one. This file builds the mechanism up from first principles: self-attention, then multi-head attention, then positional encoding, then the three major layout variants (encoder-decoder, encoder-only, decoder-only), the pre-LN vs. post-LN debate, a short tour of 2025-2026 refinements to the block (gated attention, local/global attention, hyper-connections, attention residuals), the historical lineage from the original 2017 paper to today's frontier models, and the scaling laws that connect architecture choices to compute and data budgets.

## Why attention needed to exist

As covered in [rnn-lstm-gru.md](rnn-lstm-gru.md), Bahdanau/Luong attention let a seq2seq decoder look back at every encoder position instead of relying on a single bottleneck vector. But the encoder and decoder in that setup were still RNNs — processing their sequences one token at a time, with each step depending on the previous one. This has two consequences worth naming explicitly: it's inherently sequential (you can't compute time step 50 until you've computed time step 49), which limits how well it parallelizes on hardware built to do many independent computations at once (GPUs/TPUs); and it still suffers from the vanishing-gradient-over-distance problem, since information about a token far in the past has to flow through many sequential hidden-state updates to affect a token far in the future. The Transformer's central idea is to keep the attention mechanism but throw away the recurrence entirely — process the whole sequence at once, and let attention itself (not a recurrent hidden state) carry information between positions.

## Self-attention, built up step by step

**The goal.** For each position in a sequence, produce a new representation that incorporates relevant information from every other position — dynamically, based on content, not a fixed pattern.

**Queries, keys, and values, from first principles.** For each input position (e.g., a token's embedding vector — see the glossary for "embedding"), the model computes three different vectors by multiplying that position's input vector by three separate learned weight matrices:

```
q = x · W_Q      (query)
k = x · W_K      (key)
v = x · W_V      (value)
```

Walkthrough with an intuitive analogy: think of this like a soft, differentiable lookup in a dictionary. The **query** represents "what am I currently looking for," computed from the current position. The **key** represents "what do I contain / advertise," computed from every position (including the current one). The **value** represents "what information do I actually offer if you attend to me," also computed from every position. To decide how much a given position should attend to every other position, you compare that position's query against every position's key (via a dot product — a similarity measure: two vectors pointing in similar directions have a large dot product); this comparison, after some normalization, produces a set of attention weights, and the position's new representation is the weighted sum of every position's *value* vector, using those weights.

The critical thing to notice: unlike a CNN filter (fixed weights, same computation regardless of content — see [cnn-family.md](cnn-family.md)) or an RNN's fixed recurrence, the "weights" used to combine information here — the attention weights — are computed dynamically from the actual content of the sequence at inference/training time, not fixed in advance. This is what makes attention a **content-based** mechanism rather than a **position-based** one (though positional encoding, covered below, adds position information back in, since raw attention has no inherent notion of order at all).

## Scaled dot-product attention

**The equation.**

```
Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V
```

Walkthrough, term by term:
- Q, K, V are matrices — one query/key/value vector per position in the sequence, stacked into rows.
- Q·Kᵀ computes the dot product of every query against every key, producing a matrix of raw similarity scores (one row per query position, one column per key position — an n×n matrix for a sequence of length n).
- Dividing by √d_k (the square root of the key vectors' dimensionality) is the "scaled" part. Without this scaling, as d_k grows, the dot products tend to grow large in magnitude (since they're sums of d_k individual products), which pushes the subsequent softmax into a regime where its gradient becomes very small (a saturated softmax — nearly all its probability mass concentrated on one entry, with tiny gradients everywhere) and hurts training stability. Dividing by √d_k keeps the dot products in a well-behaved range regardless of dimensionality.
- softmax converts each row of raw scores into a valid probability distribution (summing to 1) — see [loss-functions.md](../01-foundations/loss-functions.md) for the softmax mechanics.
- Multiplying by V takes, for each query position, a weighted sum of every position's value vector, using that query's attention-weight row as the weights.

The net effect: every position's new representation is a content-dependent blend of every other position's information, with the blending weights determined by how relevant each other position's key is to this position's query.

**The data flow, as a picture.** For a single query position attending over a 3-token sequence:

```
                 ┌──────── keys ────────┐
   query q ──┬──►  k₁      k₂      k₃
             │    (dot)   (dot)   (dot)      ← q·kᵢ : "how relevant is each position to me?"
             │      │       │       │
             │   ÷√d_k    ÷√d_k   ÷√d_k       ← scale down
             │      └───────┼───────┘
             │           softmax               ← turn scores into weights that sum to 1
             │         w₁   w₂   w₃            e.g.  0.1  0.7  0.2
             │          │    │    │
   values ───┼──►  v₁   v₂   v₃                ← each position also offers a value vector
             │       ×0.1 ×0.7 ×0.2
             └────────►  Σ  = output           ← weighted sum: 0.1·v₁ + 0.7·v₂ + 0.2·v₃
```

**A tiny worked example, so "weighted sum of values" is concrete.** Suppose after computing and scaling the dot products, one query's three scores are [1.0, 3.0, 1.0]. Softmax turns these into weights ≈ [0.11, 0.79, 0.11] (the middle position dominates because its score was highest). If the three value vectors happen to be v₁ = [2, 0], v₂ = [0, 4], v₃ = [1, 1], the output for this query is 0.11·[2,0] + 0.79·[0,4] + 0.11·[1,1] ≈ [0.33, 3.28] — overwhelmingly shaped by v₂, because the query found position 2 most relevant. That is the entire mechanism: relevance scores become weights, weights blend the values. Everything else in a Transformer is bookkeeping around this operation.

**Causal masking (brief preview).** For decoder-only, autoregressive generation (see [autoregressive-generation.md](../04-generative-models/autoregressive-generation.md)), each position must only be allowed to attend to *earlier* positions (it shouldn't get to "see the future" it's supposed to be predicting). This is implemented simply by setting the raw attention scores for any position-pair where the key position comes after the query position to negative infinity before the softmax — softmax then assigns those positions exactly zero weight.

**A clarification that resolves a very common confusion.** "Process the whole sequence at once" is true during *training* (and during the "prefill" of a prompt at inference), where all positions and their correct next-tokens are known up front, so the whole n×n attention matrix can be computed in one parallel pass — this parallelism is the Transformer's headline advantage over RNNs. But during *generation*, the model still produces tokens strictly one at a time (it can't compute token 51 before it has decided token 50, because token 50 becomes part of token 51's input). Attention removes the *training-time* sequential bottleneck, not the fundamental left-to-right nature of generating text. This distinction is exactly why the KV cache (see [kv-cache-and-attention-optimization.md](../06-inference-optimization/kv-cache-and-attention-optimization.md)) exists — it stores the keys and values from already-generated tokens so they don't have to be recomputed on every one of those sequential generation steps.

## Multi-head attention

**The idea.** Rather than computing a single attention pattern, split Q, K, V into several smaller "heads," each with its own independently-learned W_Q, W_K, W_V projections, run scaled dot-product attention separately within each head, and concatenate the results back together (followed by one more learned linear projection).

```
head_i = Attention(Q·W_Q_i, K·W_K_i, V·W_V_i)
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_O
```

Walkthrough: a single attention head can only really express one "type" of relevance pattern well at a time (e.g., "attend to the subject of the sentence"). Multiple heads let the model simultaneously track several different kinds of relationships in parallel — one head might learn to track syntactic dependencies (like subject-verb agreement), another might track coreference (which pronoun refers to which noun), another might attend mostly to nearby positions, and so on — each within its own lower-dimensional subspace, then combine all these perspectives together via the final W_O projection. This is analogous to how a CNN layer learns many different filters in parallel rather than just one (see [cnn-family.md](cnn-family.md)), giving the layer more representational capacity for a similar total computational budget.

## The feedforward sub-layer (the other half of the block)

It's easy to read this far and conclude a Transformer "is attention," but that's only half the block — and, by parameter count, usually the smaller half. Every Transformer block is **attention followed by a position-wise feedforward network (FFN)**, and the FFN typically holds roughly two-thirds of the block's parameters and a comparable share of its compute.

**What it is.** The FFN is a small two-layer neural network applied *independently and identically to each position* (the same weights for every token): it projects each position's vector up to a much larger hidden dimension (commonly 4× the model's width), applies a nonlinearity, and projects back down.

```
FFN(x) = W₂ · nonlinearity(W₁ · x + b₁) + b₂
```

**The division of labor.** A useful (if simplified) mental model: attention is where tokens *mix and exchange* information across positions ("what should I pay attention to elsewhere?"), while the FFN is where each token *processes and transforms* the information it has gathered, in isolation ("now that I've gathered context, what do I make of it?"). Attention moves information between positions; the FFN does per-position computation on it. This matters for the rest of the repository: the FFN is the sub-layer that Mixture-of-Experts replaces with many parallel experts (see [mixture-of-experts.md](mixture-of-experts.md) — MoE is fundamentally "swap the one FFN for many, and route each token to a few"), and a good deal of interpretability research (see [open-problems.md](../09-roadmaps/open-problems.md)) suggests much of a model's stored factual "knowledge" lives in these FFN weights rather than in the attention layers.

**The nonlinearity.** Early Transformers used ReLU (see [cnn-family.md](cnn-family.md)); most modern LLMs use a smoother gated variant such as GELU or, very commonly, SwiGLU (a gated unit where one linear projection modulates another). The differences are incremental — the point is that this nonlinearity is what lets the network represent something more expressive than a single big linear map.

## Positional encoding

**The problem.** Self-attention, as described above, is fundamentally **permutation-equivariant** — if you shuffled the order of the input positions, the computed outputs would just be shuffled the same way, with no other change (equivariant means "permute the input, and the output permutes identically"; this is subtly different from permutation-*invariant*, which would mean the output doesn't change at all). Either way, the consequence is the same and it's a problem: attention has no built-in notion of *order*, and word order obviously matters ("dog bites man" ≠ "man bites dog"). Some explicit signal about position needs to be injected.

**Sinusoidal positional encoding** (used in the original 2017 Transformer). A fixed (not learned) vector is added to each position's input embedding, where each dimension of that vector is a sine or cosine function of the position, at a different frequency per dimension:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
```

Walkthrough: this produces a unique "fingerprint" vector for every position, using a range of frequencies (some dimensions oscillate quickly with position, others slowly), which the authors chose specifically because sinusoids have a convenient mathematical property: the encoding for position (pos + k) can be expressed as a fixed linear transformation of the encoding for position pos, which the authors hypothesized would make it easier for the model to learn to attend by *relative* position.

**Learned positional encoding.** A simpler alternative: just give every position its own learned embedding vector (looked up from a table, exactly like a token embedding), trained via backpropagation like any other parameter, rather than fixed in advance. This is simpler to implement but doesn't automatically generalize to sequence lengths longer than what was seen during training (there's no learned embedding for a position index the model never encountered), whereas sinusoidal encoding can, in principle, be computed for arbitrary positions.

**RoPE (Rotary Position Embedding).** The current dominant approach in large language models as of late 2026.

- **Origin.** Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021).
- **Core mechanism.** Instead of adding a positional vector to the input embedding, RoPE encodes position by *rotating* the query and key vectors (in pairs of dimensions, treated as 2D planes) by an angle proportional to their position in the sequence, before computing the attention dot product.
- **Why it mattered.** This construction has an elegant property: the dot product between a query at position m and a key at position n, after both have been rotated by RoPE, ends up depending only on their *relative* distance (m − n), not their absolute positions. This gives the "relative position awareness" that sinusoidal encoding only approximately hinted at, in an exact, mathematically clean form, and it tends to generalize better to sequence lengths beyond what was seen in training (an important practical property, since production LLMs are often asked to handle longer contexts at inference than they were originally trained on) — though extending well beyond the training length still typically requires additional techniques (interpolation/extrapolation schemes for the rotation frequencies) to work well in practice.
- **Current status.** RoPE is the default positional encoding scheme in most modern open-weight and frontier LLMs as of late 2026, having displaced both sinusoidal and simple learned positional encodings for large-scale language model pretraining. A notable exception is **NoPE** (no positional encoding at all): Moonshot's Kimi Linear and Kimi K3 hybrids apply no explicit position signal in any layer, relying on their recurrent linear-attention layers — which read tokens in order — to carry order information; see [state-space-models.md](state-space-models.md).

## Encoder-decoder, encoder-only, and decoder-only architectures

The original Transformer paper introduced an **encoder-decoder** design: an encoder stack processes the entire input sequence (using unrestricted, "bidirectional" self-attention — every position can see every other position, since the full input is available upfront), and a decoder stack generates the output sequence one token at a time, using causally-masked self-attention over what it's generated so far, plus **cross-attention** (a variant where queries come from the decoder but keys/values come from the encoder's output — letting the decoder look back at the input, directly analogous to Bahdanau/Luong attention). This layout is a natural fit for tasks with a genuinely distinct input and output (machine translation being the paper's original target task).

Two simplified variants emerged and came to dominate different niches:

**Encoder-only (BERT-style).** Origin: Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (2018). Uses only the encoder stack, with unrestricted bidirectional attention over the whole input. Trained via masked language modeling (randomly hide some input tokens and predict them from surrounding context in both directions — see [pretraining-strategies.md](../05-training-methodology/pretraining-strategies.md)). This bidirectional context makes encoder-only models very effective at producing rich representations for *understanding* tasks (classification, extracting an answer span from a passage, sentence-similarity/embedding tasks) but they are not naturally suited to open-ended generation, since generation requires producing tokens one at a time without seeing the "future" tokens you haven't generated yet — something bidirectional attention structurally assumes access to.

**Decoder-only (GPT-style).** Origin: Radford et al. (OpenAI), "Improving Language Understanding by Generative Pre-Training" (GPT-1, 2018). Uses only the decoder stack (with causally-masked self-attention, no cross-attention since there's no separate encoder), trained via next-token prediction (predict each token from only the tokens before it — see [autoregressive-generation.md](../04-generative-models/autoregressive-generation.md)).

**Why decoder-only won for generative LLMs.** A few converging reasons, worth stating plainly since this is one of the most consequential architecture decisions in the field's recent history: (1) next-token prediction on raw, unlabeled text is a training objective with essentially unlimited free supervision — every token in every document is simultaneously a training example, with no manual labeling or masking-scheme design needed, which matters enormously once you're trying to use internet-scale text; (2) a single decoder-only model naturally unifies "understanding" and "generation" — the same next-token-prediction objective, applied at large enough scale, produces a model that can also answer questions, summarize, and follow instructions, without needing a task-specific architecture or fine-tuning head for each capability; (3) decoder-only models are simpler architecturally (no separate encoder, no cross-attention) which simplifies the training and serving infrastructure at a scale where every architectural complexity has a real engineering cost; and (4) empirically, decoder-only models trained at scale turned out to generalize to an enormous range of downstream tasks via prompting alone (zero-shot and few-shot — see the glossary), a capability that became the central finding of the GPT-2/GPT-3 line of work (see [08-history/timeline-2017-2023.md](../08-history/timeline-2017-2023.md)). As of late 2026, essentially every frontier general-purpose LLM (across all major labs) is decoder-only; encoder-only models remain in active, genuine use for embedding/retrieval and classification tasks where bidirectional context is a real advantage and open-ended generation isn't needed, and true encoder-decoder Transformers persist in some translation-specific and other sequence-to-sequence-shaped applications.

## Pre-LN vs. post-LN

**The question.** Where, exactly, should Layer Normalization (see [regularization-techniques.md](../01-foundations/regularization-techniques.md)) sit relative to a Transformer block's attention and feedforward sub-layers?

**Post-LN (original 2017 design).** Each sub-layer's output is added to its input via a residual connection (see [cnn-family.md](cnn-family.md) for the general concept), and *then* normalized: `output = LayerNorm(x + Sublayer(x))`.

**Pre-LN (now the dominant choice).** Normalization is applied *before* the sub-layer, and the residual connection bypasses the normalization entirely: `output = x + Sublayer(LayerNorm(x))`.

**Why pre-LN won out.** With post-LN, the residual path itself passes through a normalization operation, which — especially early in training, and especially for very deep stacks of many Transformer blocks — was found to make training less stable, often requiring a careful, slow learning-rate warmup schedule (see [optimization-algorithms.md](../01-foundations/optimization-algorithms.md)) to avoid divergence. With pre-LN, the residual path is a clean, unimpeded identity connection (nothing happens to it directly), which keeps the gradient highway that residual connections are supposed to provide fully intact, and empirically allows much deeper Transformer stacks to train stably with less fragile hyperparameter tuning. The tradeoff is that pre-LN models can, in principle, have a somewhat less normalized final output (since the very last operation isn't itself a normalization), which is why many pre-LN architectures add one final LayerNorm/RMSNorm after the entire stack, before the output projection. As of late 2026, pre-LN (or minor variants of it) is the standard choice for essentially all large-scale Transformer pretraining.

## Architecture diagram

```mermaid
flowchart TD
    subgraph "Decoder-only Transformer block (pre-LN), repeated N times"
    A[Input hidden states] --> B[RMSNorm / LayerNorm]
    B --> C["Causal Multi-Head Self-Attention (Q, K, V; RoPE applied to Q, K)"]
    C --> D["Add: residual connection"]
    A --> D
    D --> E[RMSNorm / LayerNorm]
    E --> F["Feedforward network (or MoE routing, see mixture-of-experts.md)"]
    F --> G["Add: residual connection"]
    D --> G
    G --> H[Output hidden states to next block]
    end
```

## Recent refinements to the block (2025-2026)

The core block above has been remarkably stable since about 2021, but several refinements gained real traction in 2025-2026. They are worth knowing because they now appear in released frontier-class models. Kept deliberately brief here; two larger families of changes live in other files:

- **Cheaper attention variants** — Grouped-Query Attention, Multi-head Latent Attention (MLA, which caches a small compressed latent vector per token instead of full keys and values), and sparse attention (where each query attends only to a selected subset of past tokens, e.g., DeepSeek Sparse Attention) — are covered in [kv-cache-and-attention-optimization.md](../06-inference-optimization/kv-cache-and-attention-optimization.md).
- **Hybrid architectures** that replace most attention layers with linear-attention/SSM layers (e.g., Gated DeltaNet in a 3:1 ratio with full attention) are covered in [state-space-models.md](state-space-models.md).

### Gated attention and attention sinks

**The problem: attention sinks.** Because softmax forces every query's attention weights to sum to 1, a head that finds *nothing* relevant still has to put its weight somewhere. Trained models learn to dump this excess weight on a few tokens that carry little information — most often the very first token of the sequence. These are called **attention sinks** (identified by Xiao et al., 2023, in work on streaming long inputs). Sinks are tied to "massive activations" (a handful of hidden-state values orders of magnitude larger than the rest), which complicate low-precision training and quantization (see [quantization.md](../06-inference-optimization/quantization.md)) and can destabilize training. Some designs instead add an explicit, learned "sink" for that leftover weight to go to.

**The fix: gated attention.** Qwen's gated-attention work (2025; a NeurIPS 2025 best-paper award) adds an elementwise sigmoid gate to each head's output, right after scaled dot-product attention (SDPA) and before the output projection:

```
o = SDPA(Q, K, V) ⊙ σ(x · W_g)
```

Walkthrough: σ (the sigmoid) squashes each entry of a learned projection of the token's input x into the range 0-1, and ⊙ multiplies elementwise. When a head has nothing useful to contribute for this token, the gate can simply close (values near 0) — so the head no longer needs to fake a "no-op" by parking its attention on a sink token. The paper reports that this simple change improves training stability, and largely removes attention sinks and massive activations. It is used, for example, in the full-attention layers of Qwen3-Next and Qwen3.5.

### Interleaved local and global (sliding-window) attention

**Mechanism.** In **sliding-window (local) attention**, each token attends only to the most recent W tokens (say, a few thousand) instead of the whole prefix, so that layer's compute per token and KV cache are capped at W regardless of context length. Purely local attention can't connect distant tokens directly, so modern designs **interleave** local layers with occasional **global** (full-attention) layers: the local layers handle nearby structure cheaply, and the global layers provide long-range lookup. Sliding windows date back at least to Longformer (2020) and Mistral 7B (2023); the 2024-2026 pattern is the fixed local:global layer schedule — for example the local:global layer patterns in Google's Gemma 2 and Gemma 3, and OpenAI's gpt-oss (2025), which alternates banded-window and dense attention layers. It is the attention-only cousin of the hybrid idea in [state-space-models.md](state-space-models.md): most layers are cheap and bounded-memory, a few are expensive and exact.

### Hyper-connections and DeepSeek's mHC

**Background.** The residual connection (`x + Sublayer(x)`, see the pre-LN section above) is one of the few parts of the block that had barely changed since 2015-2017. Every layer reads from and writes back into a single "residual stream" — the running hidden-state vector that flows through the network.

**Hyper-connections** (ByteDance, 2024) generalize this: instead of one residual stream, keep *n* parallel streams (say, 4 copies of the hidden vector), and use small learned matrices to decide how much of each stream feeds into the layer, how the layer's output is written back into each stream, and how the streams mix with each other from one layer to the next. This gives the network more flexible routes for information across depth. The catch: those mixing matrices are unconstrained, and multiplying many of them together across a hundred-plus layers can amplify or shrink the signal — losing the **identity-mapping property** (a layer that contributes nothing passes its input through unchanged) that made residual connections stable in the first place. This was reported to cause instability at large scale.

**mHC — Manifold-Constrained Hyper-Connections** (DeepSeek, December 2025 / January 2026) constrains the stream-mixing matrix to be **doubly stochastic**: all entries non-negative, every row and every column summing to 1 (the set of such matrices is called the Birkhoff polytope). The constraint is enforced with **Sinkhorn normalization** — alternately rescaling rows and columns to sum to 1, repeated a few times. Walkthrough of why this helps: a doubly-stochastic matrix only *redistributes* signal among the streams — like shuffling and averaging — so it cannot blow the total up or shrink it toward zero; the product of doubly-stochastic matrices is again doubly stochastic, so stacking many layers stays well-behaved; and the identity matrix is itself doubly stochastic, so the plain residual connection remains available as a special case. DeepSeek reports that mHC keeps the training stability of ordinary residuals at scale while retaining the benefits of multiple streams, and it is part of the DeepSeek-V4 architecture (reported, April 2026). Whether it becomes standard beyond DeepSeek is still open.

### Attention Residuals (AttnRes)

**The problem.** Unroll the pre-LN residual connection over depth and the input to layer l is simply the sum of everything before it: the embedding plus every earlier layer's output, each added with a fixed weight of 1. Two side effects follow. The hidden state's magnitude tends to grow as layers pile on, so each individual layer's contribution becomes a shrinking fraction of an ever-larger sum — it is "diluted." And no layer can choose what to listen to: a deep layer that would mainly benefit from, say, layer 5's output still receives the same unweighted total.

**The mechanism.** Attention Residuals (Kimi Team, March 2026) replace that fixed sum with softmax attention *across depth*. The earlier layers' outputs are treated like a short sequence, and each layer attends over them — just as token attention attends over earlier tokens, but along the depth axis instead of the sequence axis:

```
standard residual:   h_l = v_0 + v_1 + … + v_{l-1}            (every weight fixed at 1)
attention residual:  h_l = Σ_{i<l} α_{l,i} · v_i
                     α_{l,·} = softmax_i( q_l · v_i )          (q_l: one learned query vector per layer)

v_0 = token embedding, v_i = output of layer i; normalization details omitted
```

Walkthrough: because the softmax weights sum to 1, h_l is a weighted *average* of earlier outputs rather than an ever-growing sum, which keeps magnitudes in check; and because the vᵢ differ from token to token, the weights are input-dependent — for one token, layer 20 may lean mostly on layer 3, for another on layer 18. The query q_l is a learned parameter (a "pseudo-query," since it is not computed from the current token the way an ordinary attention query is). The paper reports more uniform output magnitudes and gradients across depth. *Full* AttnRes keeps every earlier layer's output for every token, so its extra memory grows with depth — O(L·d) per token for L layers of width d. *Block* AttnRes groups consecutive layers into N blocks (N much smaller than L) and attends only over the block outputs, cutting this to O(N·d) while keeping most of the gain; it is the practical version.

**Evidence and adoption.** The paper validates AttnRes on Kimi Linear (48B total / 3B active, trained on 1.4T tokens). DeepLearning.AI's *The Batch* reported that, in earlier experiments, Block AttnRes matched a standard-residual baseline with about 20% less training compute. Moonshot adopted Block AttnRes in Kimi K3 (July 2026; see [state-space-models.md](state-space-models.md)), where it reportedly adds about 4% to training cost and about 2% to inference cost (per Sebastian Raschka's architecture notes). These figures come from the developers and secondary write-ups; independent replication at scale is still thin.

**Contrast with mHC.** Both techniques revisit the residual connection, from different directions: mHC *widens* the residual path into several parallel streams mixed by constrained matrices, while AttnRes keeps a *single* stream but makes the sum over depth learned and selective. Whether either becomes standard beyond the lab that introduced it — or whether the two are complementary — is open as of late 2026.

## Lineage: from "Attention Is All You Need" to modern frontier models

**Origin.** Vaswani et al. (Google), "Attention Is All You Need" (2017) — introduced the full architecture described above (multi-head self-attention, sinusoidal positional encoding, encoder-decoder layout, post-LN), originally for machine translation.

From that starting point, the lineage most relevant to this repository runs roughly: encoder-only (BERT, 2018) and decoder-only (GPT-1, 2018) forked off as specialized variants → the GPT line (GPT-2, 2019; GPT-3, 2020) demonstrated that scaling a decoder-only model's parameters and training data produced increasingly general, few-shot-capable behavior, without architectural changes → pre-LN became standard as models got deeper → RoPE (2021) displaced sinusoidal/learned positional encoding → Mixture-of-Experts variants (see [mixture-of-experts.md](mixture-of-experts.md)) began decoupling parameter count from compute cost per token → grouped-query and multi-query attention (see [kv-cache-and-attention-optimization.md](../06-inference-optimization/kv-cache-and-attention-optimization.md)) were adopted to make serving long-context models cheaper → and by the mid-2020s, frontier models across labs are, architecturally, decoder-only Transformers (often with MoE layers) using RoPE and pre-LN/RMSNorm, differing more in scale, training data, and post-training methodology (see [05-training-methodology](../05-training-methodology/)) than in fundamental architecture. This convergence — many labs arriving at very similar core architectural choices — is itself a notable, widely-observed pattern in the field's recent history. Since 2025 the convergence has loosened somewhat at the edges — gated attention, local/global interleaving, compressed and sparse attention, hybrid linear-attention layers, and multi-stream or attention-weighted residuals (all above or linked from the previous section) now differ between labs — but the decoder-only, pre-norm, RoPE-plus-MoE skeleton remains the common core.

## Scaling laws: Kaplan et al. and Chinchilla

**Kaplan et al., "Scaling Laws for Neural Language Models" (2020).** This paper showed that a Transformer language model's loss follows a smooth, predictable power-law relationship with three quantities: model size (parameter count), dataset size (tokens seen), and compute budget (roughly, parameters × tokens processed) — larger values of each, held appropriately in relation to the others, reliably produce lower loss, in a way precise enough to extrapolate and plan large training runs in advance rather than discovering the right scale by trial and error. A specific, influential conclusion from this paper was that, given a fixed compute budget, it's better to spend it on a larger model trained on comparatively less data than to spend it more evenly — this pointed practitioners toward training very large models on datasets that, in retrospect, were undersized relative to the model.

**Hoffmann et al. (DeepMind), "Training Compute-Optimal Large Language Models" (2022) — the "Chinchilla" paper.** This work revisited the compute-allocation question with a broader set of experiments and reached a different conclusion: for a fixed compute budget, the **compute-optimal** split between model size and data size is much closer to even than Kaplan et al.'s original guidance suggested — roughly, model size and training tokens should scale together, in comparable proportion, as compute grows (a commonly cited rule of thumb from the paper is approximately 20 training tokens per parameter, though the precise ratio depends on the specifics of the experimental setup and shouldn't be treated as a rigid universal constant). Their headline empirical demonstration was Chinchilla, a smaller model trained on substantially more data than contemporaneous larger models, which outperformed those larger, "under-trained-relative-to-their-size" models at the same compute budget.

**Why this connects to architecture, not just to training methodology.** Scaling laws directly inform how big a model's layers, attention heads, and hidden dimensions should be for a given target compute/data budget, and the Chinchilla-style rebalancing toward more training data (relative to Kaplan-era guidance) is one of the reasons frontier pretraining runs since 2022 have emphasized data quantity and quality (see [curriculum-and-data-strategies.md](../05-training-methodology/curriculum-and-data-strategies.md)) as heavily as raw parameter count. It's also worth being honest about a limitation here: these scaling laws describe pretraining loss as a function of compute/data/parameters — they don't, by themselves, predict downstream task performance, post-training behavior, or the effects of techniques like RLHF (see [rlhf-and-alignment.md](../05-training-methodology/rlhf-and-alignment.md)), all of which have become at least as important as raw pretraining scale to a frontier model's real-world usefulness.

## Comparison table

| Variant | Attention pattern | Trained via | Best suited for | Still relevant (2026)? |
|---|---|---|---|---|
| Encoder-decoder | Bidirectional (encoder) + causal + cross-attention (decoder) | Task-specific (e.g., translation pairs) | Distinct-input/output sequence tasks | Niche (translation-specific systems) |
| Encoder-only (BERT-style) | Bidirectional | Masked language modeling | Classification, embeddings, retrieval | Yes — dominant for embedding/retrieval |
| Decoder-only (GPT-style) | Causal (masked) | Next-token prediction | Open-ended generation, general-purpose LLMs | Yes — dominant for frontier general-purpose models |

## Relationship to other algorithms

- Self-attention's Q/K/V mechanism is the direct generalization of Bahdanau/Luong attention — see [rnn-lstm-gru.md](rnn-lstm-gru.md).
- Residual connections and normalization layers are covered generally in [cnn-family.md](cnn-family.md) and [regularization-techniques.md](../01-foundations/regularization-techniques.md); this file covers their specific placement within a Transformer block, and recent changes to the residual connection itself (mHC, Attention Residuals).
- The feedforward sub-layer within a Transformer block is where Mixture-of-Experts routing is inserted in modern MoE architectures — see [mixture-of-experts.md](mixture-of-experts.md).
- Attention's O(n²) cost in sequence length n is the direct motivation for state space models (see [state-space-models.md](state-space-models.md)) and for most of [06-inference-optimization](../06-inference-optimization/) (FlashAttention, KV cache management, GQA/MQA, speculative decoding).
- Cheaper attention variants (GQA/MQA, MLA, sparse attention) are covered in [kv-cache-and-attention-optimization.md](../06-inference-optimization/kv-cache-and-attention-optimization.md); hybrid linear-attention/full-attention stacks (Gated DeltaNet) in [state-space-models.md](state-space-models.md).
- Attention sinks and massive activations matter for low-precision formats — see [quantization.md](../06-inference-optimization/quantization.md).
- Next-token prediction training is covered in depth in [autoregressive-generation.md](../04-generative-models/autoregressive-generation.md) and [pretraining-strategies.md](../05-training-methodology/pretraining-strategies.md).

## Sources

- Vaswani et al., "Attention Is All You Need" (2017)
- Devlin, Chang, Lee, Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding" (2018)
- Radford et al., "Improving Language Understanding by Generative Pre-Training" (2018) [GPT-1]
- Radford et al., "Language Models are Unsupervised Multitask Learners" (2019) [GPT-2]
- Brown et al., "Language Models are Few-Shot Learners" (2020) [GPT-3]
- Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021)
- Kaplan et al., "Scaling Laws for Neural Language Models" (2020)
- Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022) [Chinchilla]
- Xiao et al., "Efficient Streaming Language Models with Attention Sinks" (2023)
- Qwen Team, "Gated Attention for Large Language Models" (2025; NeurIPS 2025 best paper award) [gated attention]
- Beltagy, Peters, Cohan, "Longformer: The Long-Document Transformer" (2020); Jiang et al., "Mistral 7B" (2023) [sliding-window attention]
- Gemma Team (Google), Gemma 2 (2024) and Gemma 3 (2025) technical reports; OpenAI, gpt-oss model card (2025) [interleaved local/global attention]
- Zhu et al. (ByteDance), "Hyper-Connections" (2024)
- DeepSeek-AI, "mHC: Manifold-Constrained Hyper-Connections" (December 2025 / January 2026)
- Sinkhorn, Knopp, "Concerning nonnegative matrices and doubly stochastic matrices" (1967) [Sinkhorn normalization]
- DeepSeek-AI, DeepSeek-V4 technical report (April 2026, reported) [mHC in production]
- Kimi Team, "Attention Residuals" (arXiv 2603.15031, 2026) [AttnRes; Full vs. Block; validated on Kimi Linear 48B/3B, 1.4T tokens]
- DeepLearning.AI, *The Batch* (2026) [Block AttnRes ~20% training-compute saving; reported]
- S. Raschka, notes on the Kimi K3 architecture (2026) [AttnRes overhead in Kimi K3, ~4% training / ~2% inference; reported]
- Moonshot AI, Kimi K3 model card (GitHub MoonshotAI/Kimi-K3, July 2026) [Block AttnRes in production; NoPE]
