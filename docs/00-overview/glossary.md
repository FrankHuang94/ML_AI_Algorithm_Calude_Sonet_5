# Glossary

A living, alphabetized list of every jargon term used in this repository. Each entry gets a one-line definition and a link to the file where it's covered in depth (if any single file "owns" it). This file is appended to throughout the build — if you find a term used in a doc file that isn't listed here, that's a bug; please add it.

## How to use this

Files in this repository define jargon inline on first use with a short parenthetical, per the audience calibration in [scope-and-methodology.md](scope-and-methodology.md). This glossary exists so you don't have to hunt through files to re-find a definition, and so terminology stays consistent repo-wide (the same concept should never have two different names in two different files).

## Term count by letter (as of last full build pass)

| A | B | C | D | E | F | G | H | I | K | L | M | N | O | P | Q | R | S | T | U | V | W | Z | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 3 | 10 | 13 | 8 | 5 | 12 | 6 | 5 | 4 | 9 | 15 | 2 | 4 | 7 | 4 | 9 | 12 | 7 | 1 | 2 | 3 | 1 | 154 |

---

## A

- **Ablation** — an experiment where you remove or disable one component of a system (a layer, a loss term, a training trick) and re-measure performance, to find out how much that component actually contributed. If removing it doesn't hurt performance, it wasn't pulling its weight. Covered in: [scope-and-methodology.md](scope-and-methodology.md).
- **Actor-critic** — an RL method combining a policy ("actor," which chooses actions) with a learned value function ("critic," which judges how good those actions were relative to expectation), used to reduce policy-gradient variance. Covered in: [policy-gradient-methods.md](../07-reinforcement-learning/policy-gradient-methods.md).
- **Advantage (RL)** — how much better or worse an action turned out relative to a baseline expectation for that state, used to scale policy gradient updates. Covered in: [policy-gradient-methods.md](../07-reinforcement-learning/policy-gradient-methods.md).
- **Agentic** — describes a model trained/used to take multi-step actions (using tools, calling APIs, operating with reduced step-by-step supervision) toward a longer-horizon goal, rather than just answering a single prompt. Covered in: [timeline-2023-present.md](../08-history/timeline-2023-present.md).
- **Agentic RL** — reinforcement learning over multi-turn episodes in which the model calls tools or runs code in a sandbox and is rewarded for completing the overall task. Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).
- **Alignment** — training a model to behave in accordance with human intentions and values (helpful, honest, harmless), as opposed to merely predicting statistically likely text. Covered in: [rlhf-and-alignment.md](../05-training-methodology/rlhf-and-alignment.md).
- **All-reduce** — a collective communication operation where every device in a distributed training job ends up with the combined (e.g., summed/averaged) value of some quantity (typically gradients) computed across all devices. Covered in: [distributed-training.md](../05-training-methodology/distributed-training.md).
- **All-to-all (communication)** — a collective operation in which every device sends a different chunk of data to every other device; used to dispatch tokens to, and collect them from, experts placed on different devices. Covered in: [distributed-training.md](../05-training-methodology/distributed-training.md).
- **Attention** — a mechanism that computes relevance scores between a query and a set of candidate items, converts them to weights (typically via softmax), and takes a weighted sum of the candidates; originated in seq2seq translation (Bahdanau/Luong attention) and generalized into Transformer self-attention. Covered in: [rnn-lstm-gru.md](../03-deep-learning-architectures/rnn-lstm-gru.md); see also [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Attention Residuals (AttnRes)** — a 2026 replacement (Moonshot) for the fixed, equal-weight sum in residual connections: each layer takes a softmax-attention-weighted mix of earlier layers' outputs (attention across depth); the Block AttnRes variant attends over block outputs to save memory; used in Kimi K3. Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Attention sink** — a token (often the first) on which attention heads "park" leftover attention weight because softmax weights must sum to 1, even when nothing is relevant. Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Auxiliary-loss-free load balancing** — balancing MoE expert usage by adding a per-expert bias to routing scores (nudged down for overloaded experts, up for underused ones) instead of adding an extra loss term; popularized by DeepSeek-V3. Covered in: [mixture-of-experts.md](../03-deep-learning-architectures/mixture-of-experts.md).

## B

- **Benchmark** — a standardized dataset/task pair (plus a scoring rule) used to compare models against each other under identical conditions. "SOTA on benchmark X" means "best published score on that specific standardized test," which is narrower than "best model overall." Covered in: [scope-and-methodology.md](scope-and-methodology.md).
- **Bias-variance tradeoff** — the tension between systematic error from a model's assumptions being wrong (bias) and sensitivity to the particular training sample used (variance); ensembles like bagging primarily reduce variance. Covered in: [ensemble-methods.md](../02-classical-ml/ensemble-methods.md).
- **Bootstrapping (RL sense)** — updating a value estimate using the model's own current (imperfect) estimate of future value, rather than waiting for a fully-observed outcome. Covered in: [value-based-methods.md](../07-reinforcement-learning/value-based-methods.md).

## C

- **Calibration** — how well a model's stated confidence (predicted probability) matches its actual empirical accuracy. A well-calibrated model that says "80% confident" is right about 80% of the time. Covered in: [regularization-techniques.md](../01-foundations/regularization-techniques.md).
- **Catastrophic forgetting** — when training a model on new data degrades or erases previously-learned capabilities, a core obstacle to practical continual/online learning. Covered in: [open-problems.md](../09-roadmaps/open-problems.md).
- **Causal masking** — in self-attention, blocking each position from attending to later positions (by setting their scores to negative infinity before softmax) so a model can't "see the future" it's supposed to predict. Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Chain of thought (CoT)** — intermediate reasoning steps a model writes out as tokens before its final answer; reasoning models are trained to produce long chains of thought. Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).
- **Compressed Sparse Attention (CSA) / Heavily Compressed Attention (HCA)** — DeepSeek-V4's attention variants (2026, reported): CSA compresses small groups of tokens into single KV entries and attends to the top-k selected entries plus a recent window; HCA attends densely over much more heavily compressed blocks. Covered in: [kv-cache-and-attention-optimization.md](../06-inference-optimization/kv-cache-and-attention-optimization.md).
- **Compute-optimal** — the allocation of a fixed training compute budget between model size and data size that minimizes loss; the Chinchilla paper's central finding. Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Conditional memory (Engram)** — a second sparsity axis next to MoE (DeepSeek, 2026): a very large table of N-gram embeddings looked up in constant time by hashing the most recent tokens and gated into the hidden state; because lookups depend only on the input, the table can live in cheap host memory. Covered in: [mixture-of-experts.md](../03-deep-learning-architectures/mixture-of-experts.md).
- **Credit assignment problem** — the RL difficulty of determining which earlier actions deserve credit (or blame) for a reward that arrives much later; nearly every RL algorithm is a different answer to it. Covered in: [value-based-methods.md](../07-reinforcement-learning/value-based-methods.md).
- **Cross-attention** — an attention variant where queries come from one sequence (e.g., a decoder) and keys/values come from another (e.g., an encoder's output), letting one sequence look back at another. Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Cross-entropy** — a loss function measuring the gap between a predicted probability distribution and the true target distribution; equals the true distribution's entropy plus the KL divergence between true and predicted. The standard loss for classification and language modeling. Covered in: [loss-functions.md](../01-foundations/loss-functions.md).

## D

- **DAPO** — a 2025 refinement of GRPO (ByteDance Seed) adding a higher upper clip bound ("clip-higher"), dynamic sampling that drops all-correct/all-wrong groups, and a token-level loss. Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).
- **Data leakage** — when information about the target variable inadvertently leaks into features during preprocessing, inflating training/validation performance in a way that doesn't generalize. Covered in: [ensemble-methods.md](../02-classical-ml/ensemble-methods.md).
- **DDIM (Denoising Diffusion Implicit Models)** — a technique for sampling from a trained diffusion model in fewer, larger, deterministic steps, speeding up generation without retraining. Covered in: [diffusion-models.md](../04-generative-models/diffusion-models.md).
- **Decision boundary** — the dividing surface in feature space where a classifier switches from predicting one class to another; its shape (straight line, staircase, smooth curve) characterizes the classifier. Covered in: [supervised-learning.md](../02-classical-ml/supervised-learning.md).
- **Degeneration** — a failure mode of likelihood-maximizing text decoding (greedy/beam search) producing repetitive, generic, or looping output rather than varied, human-like text. Covered in: [autoregressive-generation.md](../04-generative-models/autoregressive-generation.md).
- **Delta rule (linear attention)** — a memory-write rule that first reads what the memory currently returns for a key and writes only the correction; equivalent to one gradient step on the memory's prediction error. Covered in: [state-space-models.md](../03-deep-learning-architectures/state-space-models.md).
- **Diffusion language model (dLLM)** — a text generator that starts from a fully masked sequence and unmasks many tokens in parallel over a few refinement steps, instead of generating one token at a time. Covered in: [diffusion-models.md](../04-generative-models/diffusion-models.md).
- **Disaggregated serving (prefill/decode disaggregation)** — running the compute-bound prefill phase and the memory-bandwidth-bound decode phase of LLM inference on separate GPU pools, transferring the KV cache between them. Covered in: [serving-and-batching.md](../06-inference-optimization/serving-and-batching.md).
- **Discriminative vs. generative model** — a discriminative model learns the boundary between classes directly (P(class\|features)); a generative model models what each class's data looks like (P(features\|class)) and applies Bayes' rule to classify. Covered in: [supervised-learning.md](../02-classical-ml/supervised-learning.md).
- **Disentanglement** — a property of a latent representation in which separate dimensions capture separate, independent factors of variation (e.g., rotation vs. size); encouraged by β-VAE. Covered in: [vaes.md](../04-generative-models/vaes.md).
- **Distillation (knowledge distillation)** — training a smaller "student" model to reproduce a larger "teacher" model's output distribution, producing a smaller, cheaper model that often outperforms one trained from scratch on hard labels alone. Covered in: [pruning-and-distillation.md](../06-inference-optimization/pruning-and-distillation.md).
- **Dr. GRPO** — a 2025 GRPO variant ("GRPO done right") that removes length and standard-deviation normalization, which biased training toward long wrong answers and toward too-easy or too-hard questions. Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).
- **Dual-use capability / gated release** — a capability (e.g., finding software vulnerabilities) that serves both defensive and offensive uses; a gated (staged) release first gives such a model to vetted users before broad availability. Covered in: [open-problems.md](../09-roadmaps/open-problems.md).

## E

- **EAGLE (speculative decoding)** — a family of draft heads that predict upcoming tokens from the target model's own internal features rather than using a separate small model; EAGLE-3 (2025) uses features from multiple layers. Covered in: [speculative-decoding.md](../06-inference-optimization/speculative-decoding.md).
- **ELBO (Evidence Lower BOund)** — a computable lower bound on a generative model's (otherwise intractable) data likelihood, consisting of a reconstruction term and a KL-divergence regularization term; the training objective for VAEs. Covered in: [vaes.md](../04-generative-models/vaes.md).
- **Embedding** — a dense numerical vector representing an input (a word, image, user, etc.) in a learned space where geometric distance corresponds to semantic similarity. Covered in: [loss-functions.md](../01-foundations/loss-functions.md) (contrastive losses); see also [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Entropy** — a measure of the inherent uncertainty (or information content) in a probability distribution; zero for a fully predictable outcome, maximal when all outcomes are equally likely. Covered in: [loss-functions.md](../01-foundations/loss-functions.md).
- **Expert parallelism** — placing different MoE experts on different devices and routing each token to the devices holding its selected experts. Covered in: [distributed-training.md](../05-training-methodology/distributed-training.md).
- **Exposure bias** — the train/test mismatch that arises when a model only ever imitates reference text and never learns to recover from its own mistakes; on-policy training addresses it. Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).
- **𝔼 (expectation)** — the average value of a quantity, weighted by how likely each outcome is; standard notation in ML papers for "averaged over the data" or "averaged over samples from a distribution." Covered in: [gans.md](../04-generative-models/gans.md).
- **Experience replay** — storing an RL agent's past experiences in a buffer and training on randomly-sampled batches from it, rather than on the temporally-correlated stream as it's experienced, to stabilize training. Covered in: [value-based-methods.md](../07-reinforcement-learning/value-based-methods.md).

## F

- **Feedforward network (FFN)** — the position-wise two-layer sub-network in each Transformer block (applied identically to every token); holds most of a block's parameters and is what Mixture-of-Experts replaces with many experts. Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Few-shot (learning/prompting)** — giving a model a handful (typically 1-100) of example input/output pairs at inference time (in the prompt, not via weight updates) and expecting it to generalize the pattern to a new input. Contrast with zero-shot. Covered in: [scope-and-methodology.md](scope-and-methodology.md).
- **FLOPs (floating-point operations)** — a measure of computational cost; used to quantify how much compute a model requires to process a token, train, or run inference. Covered in: [mixture-of-experts.md](../03-deep-learning-architectures/mixture-of-experts.md).
- **Flow matching / rectified flow** — a generative-model training objective that learns a velocity field transporting noise to data along (ideally straight) paths; closely related to diffusion and increasingly used for large image/video generators. Covered in: [diffusion-models.md](../04-generative-models/diffusion-models.md).
- **FP8 / mixed-precision training** — doing the bulk matrix multiplications in a low-precision format (8-bit floating point) while keeping master weights and sensitive operations in higher precision; shown at frontier scale by DeepSeek-V3. Covered in: [pretraining-strategies.md](../05-training-methodology/pretraining-strategies.md).

## G

- **Gated attention** — an elementwise sigmoid gate applied to each head's attention output, letting heads switch off; reduces attention sinks and improves training stability (NeurIPS 2025 best paper). Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Gated DeltaNet** — a linear-attention layer that combines the delta rule with a learned, input-dependent decay of its fixed-size state; the workhorse of 2025-2026 hybrid models such as Qwen3-Next and Qwen3.5. Covered in: [state-space-models.md](../03-deep-learning-architectures/state-space-models.md).
- **GELU / SwiGLU** — smooth (GELU) and gated (SwiGLU) activation functions used in the feedforward sub-layers of modern Transformers, in place of the older ReLU. Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Generalization** — how well a model performs on data it did not train on, as opposed to how well it merely memorized its training set. The entire point of regularization is to improve this. Covered in: [regularization-techniques.md](../01-foundations/regularization-techniques.md).
- **Gradient** — the vector of partial derivatives of the loss function with respect to every model parameter; points in the direction of steepest increase of the loss, so training steps move opposite to it. Covered in: [optimization-algorithms.md](../01-foundations/optimization-algorithms.md).
- **Gradient clipping** — rescaling the gradient vector so its norm never exceeds a fixed threshold, to prevent a single abnormally large gradient from destabilizing training. Covered in: [optimization-algorithms.md](../01-foundations/optimization-algorithms.md).
- **Gradient explosion** — a failure mode where gradients grow multiplicatively as they're backpropagated through many layers or time steps, producing enormous, destabilizing updates. Contrast with vanishing gradients. Covered in: [optimization-algorithms.md](../01-foundations/optimization-algorithms.md).
- **Gradient vanishing** — the opposite failure mode from gradient explosion: gradients shrink toward zero as they propagate backward through many layers/time steps, so early layers stop learning. Covered in: [rnn-lstm-gru.md](../03-deep-learning-architectures/rnn-lstm-gru.md).
- **GroupNorm (Group Normalization)** — a normalization scheme that normalizes over a group of feature channels per example; batch-independent like LayerNorm, and common in diffusion-model U-Nets. Covered in: [regularization-techniques.md](../01-foundations/regularization-techniques.md).
- **GRPO (Group Relative Policy Optimization)** — an RL algorithm for LLMs that removes PPO's separate value model by using the average score of a group of sampled responses as the baseline; prominent in reasoning-model training; refined in 2025 by DAPO, Dr. GRPO and GSPO. Covered in: [rlhf-and-alignment.md](../05-training-methodology/rlhf-and-alignment.md); see also [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md) and [policy-gradient-methods.md](../07-reinforcement-learning/policy-gradient-methods.md).
- **GSPO (Group Sequence Policy Optimization)** — a 2025 GRPO variant (Qwen) that computes the importance ratio and clipping per whole sequence instead of per token; more stable, especially for RL on MoE models. Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).
- **Guidance scale** — in diffusion models, a tunable strength parameter controlling how strongly generation is pushed toward a conditioning signal (e.g., a text prompt) via classifier-free guidance. Covered in: [diffusion-models.md](../04-generative-models/diffusion-models.md).

## H

- **Hallucination** — when a model generates fluent, confident-sounding output that is factually incorrect; a consequence of training objectives that optimize for plausibility rather than verified truth. Covered in: [open-problems.md](../09-roadmaps/open-problems.md).
- **Hessian** — the matrix of second derivatives of a function; describes the local curvature of the loss landscape. Too large (parameters²) to compute directly for deep networks, which is why most training uses only first-derivative (gradient) information. Covered in: [optimization-algorithms.md](../01-foundations/optimization-algorithms.md).
- **Hidden state** — a vector maintained and updated by a recurrent network at each time step, summarizing everything relevant the network has seen so far in a sequence. Covered in: [rnn-lstm-gru.md](../03-deep-learning-architectures/rnn-lstm-gru.md).
- **Huber loss** — a regression loss that behaves like MSE for small errors and like MAE for large ones, combining smooth gradients with robustness to outliers; used in robust regression and DQN value targets. Covered in: [loss-functions.md](../01-foundations/loss-functions.md).
- **Hybrid architecture (linear + full attention)** — a model that interleaves mostly fixed-state layers (SSM or linear attention) with a minority of full-attention layers, e.g. a 3:1 ratio, to cut long-context cost while keeping precise recall. Covered in: [state-space-models.md](../03-deep-learning-architectures/state-space-models.md).
- **Hyper-connections / mHC** — a generalization of the residual connection to several parallel residual streams mixed by learned matrices; DeepSeek's mHC constrains those matrices to be doubly stochastic so training stays stable at scale. Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).

## I

- **Implicit regularization** — regularizing effects that arise as a side effect of standard training choices (SGD gradient noise, early stopping, limited precision) rather than being deliberately added; part of why very large models overfit less than their parameter count suggests. Covered in: [regularization-techniques.md](../01-foundations/regularization-techniques.md).
- **In-context learning** — performing a new task from examples supplied in the input, within a single forward pass and without any weight updates; used by LLMs and by tabular foundation models such as TabPFN. Covered in: [ensemble-methods.md](../02-classical-ml/ensemble-methods.md).
- **Inductive bias** — a built-in assumption baked into a model architecture (rather than learned from data) that makes certain patterns easier to learn; e.g., convolution's assumption that nearby pixels are related. Covered in: [cnn-family.md](../03-deep-learning-architectures/cnn-family.md).
- **Inductive vs. transductive learning** — inductive models generalize to new, unseen nodes/graphs/examples; transductive models are defined only over the fixed data seen during training and don't naturally extend beyond it. Covered in: [graph-neural-networks.md](../03-deep-learning-architectures/graph-neural-networks.md).
- **Interpretability** — the degree to which a model's internal computation and behavior can be explained in human-understandable terms; a major open problem for large neural networks. Covered in: [open-problems.md](../09-roadmaps/open-problems.md).

## K

- **Kernel trick** — a mathematical shortcut letting an algorithm (classically, SVMs) operate as if data had been mapped into a much higher-dimensional space, without ever computing that mapping explicitly, by computing dot products directly via a kernel function. Covered in: [supervised-learning.md](../02-classical-ml/supervised-learning.md).
- **Kimi Delta Attention (KDA)** — Moonshot's linear-attention layer, a refinement of Gated DeltaNet with finer-grained (per-channel) decay; used in Kimi Linear and, in a roughly 3:1 mix with gated MLA, in Kimi K3. Covered in: [state-space-models.md](../03-deep-learning-architectures/state-space-models.md).
- **KL divergence (Kullback-Leibler divergence)** — a measure of how different one probability distribution is from another (not symmetric); the standard tool for penalizing a distribution for drifting away from a reference distribution. Covered in: [loss-functions.md](../01-foundations/loss-functions.md).
- **KV cache** — stored key and value vectors from previous positions in a sequence, reused during autoregressive generation to avoid redundantly recomputing them at every step. Covered in: [kv-cache-and-attention-optimization.md](../06-inference-optimization/kv-cache-and-attention-optimization.md).

## L

- **Latent reasoning** — having a model reason in continuous hidden vectors instead of writing its chain of thought out as tokens (e.g., Coconut, 2024); a research-stage direction that could save tokens but makes the reasoning harder to read and monitor. Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).
- **Latent space / latent representation** — a learned, compressed vector representation of data (e.g., an autoencoder's bottleneck layer) capturing its important underlying factors of variation, as opposed to its raw input form. Covered in: [unsupervised-learning.md](../02-classical-ml/unsupervised-learning.md); see also [vaes.md](../04-generative-models/vaes.md).
- **LatentMoE** — an MoE design (NVIDIA Nemotron 3, 2026) in which tokens are projected down into a smaller latent space before routing and expert computation, so more, smaller experts fit at the same inference cost. Covered in: [mixture-of-experts.md](../03-deep-learning-architectures/mixture-of-experts.md).
- **Learning rate (η)** — the scalar step size controlling how far a single optimization step moves the parameters along the (negative) gradient direction. Covered in: [optimization-algorithms.md](../01-foundations/optimization-algorithms.md).
- **Lightning indexer** — the lightweight scoring module in DeepSeek's sparse attention that decides which past tokens (or compressed entries) each query attends to. Covered in: [kv-cache-and-attention-optimization.md](../06-inference-optimization/kv-cache-and-attention-optimization.md).
- **Linear attention** — attention without the softmax, which can be rewritten as a recurrence over a fixed-size matrix state, so per-token cost and memory do not grow with context length. Covered in: [state-space-models.md](../03-deep-learning-architectures/state-space-models.md).
- **Logits** — the raw, unnormalized scores a classifier produces before they're converted into probabilities (typically via softmax). Covered in: [loss-functions.md](../01-foundations/loss-functions.md).
- **Loss landscape** — the high-dimensional surface formed by plotting the loss function's value against every possible setting of the model's parameters; training is the process of finding a low point on this surface. Covered in: [optimization-algorithms.md](../01-foundations/optimization-algorithms.md).
- **Low-rank decomposition** — approximating a large matrix update as the product of two much smaller (thin) matrices, drastically reducing trainable parameters; the mechanism behind LoRA. Covered in: [finetuning-and-peft.md](../05-training-methodology/finetuning-and-peft.md).

## M

- **Markov Decision Process (MDP)** — the standard formalization of sequential decision-making: states, actions, rewards, and a policy, under the Markov property. Covered in: [value-based-methods.md](../07-reinforcement-learning/value-based-methods.md).
- **Markov property** — the assumption that the future depends on the past only through the present state, not the full history; the defining assumption of Markov chains, HMMs, and MDPs. Covered in: [probabilistic-models.md](../02-classical-ml/probabilistic-models.md); see also [value-based-methods.md](../07-reinforcement-learning/value-based-methods.md).
- **Microscaling formats (MXFP4 / NVFP4)** — low-bit floating-point formats in which small blocks of values share one scale factor: MXFP4 uses 32-value blocks with a power-of-two scale; NVFP4 uses 16-value blocks with an FP8 scale plus a per-tensor scale. Covered in: [quantization.md](../06-inference-optimization/quantization.md).
- **Mid-training** — an informally named stage between bulk pretraining and post-training that uses curated, higher-quality and reasoning-heavy data and often extends the context window. Covered in: [pretraining-strategies.md](../05-training-methodology/pretraining-strategies.md).
- **Minimax game/objective** — an optimization setup where two parties have directly opposing goals (one maximizes, one minimizes the same expression); the training framework behind GANs. Covered in: [gans.md](../04-generative-models/gans.md).
- **Mixture of Experts (MoE) / router** — an architectural pattern where many parallel sub-networks ("experts") exist, but a small router network selects only a few to process each token, decoupling total parameter count from per-token compute cost. Covered in: [mixture-of-experts.md](../03-deep-learning-architectures/mixture-of-experts.md).
- **Mode collapse** — a GAN failure mode where the generator produces only a small, non-diverse set of outputs that happen to fool the current discriminator, rather than covering the full diversity of the true data distribution. Covered in: [gans.md](../04-generative-models/gans.md).
- **Mode-covering vs. mode-seeking** — two behaviors that arise from the two directions of KL divergence: mode-covering (forward KL) spreads probability to cover all of the target distribution; mode-seeking (reverse KL) locks onto one mode and ignores others. Covered in: [loss-functions.md](../01-foundations/loss-functions.md).
- **Model collapse** — a degradation in quality/diversity that can occur when models are trained iteratively on data generated by other models, without sufficient grounding in real, diverse data. Covered in: [curriculum-and-data-strategies.md](../05-training-methodology/curriculum-and-data-strategies.md).
- **Model-free (vs. model-based) RL** — model-free methods (Q-learning, DQN, policy gradients) learn directly from experience without an explicit model of the environment's dynamics; model-based methods learn or use such a model. Covered in: [value-based-methods.md](../07-reinforcement-learning/value-based-methods.md); see also [model-based-rl.md](../07-reinforcement-learning/model-based-rl.md).
- **Momentum** — an optimization technique that accumulates a running average of past gradients and steps in that averaged direction rather than the raw current gradient, smoothing the trajectory. Covered in: [optimization-algorithms.md](../01-foundations/optimization-algorithms.md).
- **Multi-head Latent Attention (MLA)** — an attention design (DeepSeek-V2, 2024) that caches one small compressed latent vector per token and reconstructs per-head keys and values from it, shrinking the KV cache far below GQA. Covered in: [kv-cache-and-attention-optimization.md](../06-inference-optimization/kv-cache-and-attention-optimization.md).
- **Multi-Token Prediction (MTP)** — an extra training objective with heads that predict tokens several positions ahead; the extra head can later serve as a speculative-decoding draft. Covered in: [pretraining-strategies.md](../05-training-methodology/pretraining-strategies.md).
- **Muon** — a 2024 optimizer that applies orthogonalized, matrix-aware updates to a network's 2D weight matrices; validated at trillion-parameter scale in 2025-2026 (see MuonClip) and now a credible, production-proven alternative to AdamW for large-scale pretraining, with lower optimizer-state memory. Covered in: [optimization-algorithms.md](../01-foundations/optimization-algorithms.md).
- **MuonClip / QK-clip** — Muon plus a safeguard that rescales the query/key weights of any attention head whose maximum attention logit exceeds a threshold, preventing exploding logits; used to train Kimi K2 at ~1T parameters. Covered in: [optimization-algorithms.md](../01-foundations/optimization-algorithms.md).

## N

- **Nested Learning** — Google's 2025 framing of a model as nested optimization problems whose parts update at different frequencies ("continuum memory"); an early-stage approach to continual learning. Covered in: [long-term-outlook.md](../09-roadmaps/long-term-outlook.md).
- **NoPE (no positional encoding)** — omitting explicit position encodings such as RoPE from attention layers; in linear-attention hybrids like Kimi K3, the recurrent layers already carry word-order information. Covered in: [state-space-models.md](../03-deep-learning-architectures/state-space-models.md).

## O

- **On-policy distillation** — distillation in which the student generates its own outputs and the teacher scores every token (per-token reverse KL); the multi-teacher version merges several specialist RL models into one student and is the widely reported 2026 post-training pattern. Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).
- **Optimizer state** — the extra per-parameter buffers an optimizer maintains (e.g., Adam's two moment estimates); at LLM scale this can exceed the size of the model's own weights and is a major target of memory-sharding techniques. Covered in: [optimization-algorithms.md](../01-foundations/optimization-algorithms.md).
- **Overfitting** — when a model fits the training data (including its noise/quirks) so closely that it performs worse on new, unseen data than a less-fitted model would. Contrast with underfitting. Covered in: [regularization-techniques.md](../01-foundations/regularization-techniques.md).
- **Over-parameterized** — describes a network with more parameters than strictly necessary for its learned function; the empirical basis for pruning (many weights can be removed with little accuracy loss). Covered in: [pruning-and-distillation.md](../06-inference-optimization/pruning-and-distillation.md).

## P

- **PEFT (Parameter-Efficient Fine-Tuning)** — an umbrella term for fine-tuning methods (LoRA, adapters, prefix/prompt tuning) that freeze most of a pretrained model's weights and train only a small number of additional/modified parameters. Covered in: [finetuning-and-peft.md](../05-training-methodology/finetuning-and-peft.md).
- **Perplexity** — a human-interpretable transform of a language model's cross-entropy loss (e^loss); roughly, "the model is as uncertain as if choosing uniformly among this many options per token." Lower is better. Covered in: [loss-functions.md](../01-foundations/loss-functions.md).
- **Policy** — in reinforcement learning, the model/function being trained to choose actions (e.g., which token to generate); RLHF's RL stage optimizes the language model as a policy. Covered in: [rlhf-and-alignment.md](../05-training-methodology/rlhf-and-alignment.md); see also [value-based-methods.md](../07-reinforcement-learning/value-based-methods.md).
- **Post-training** — everything done to a model after pretraining: supervised fine-tuning, preference tuning, reinforcement learning, and distillation. Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).
- **Posterior collapse** — a VAE failure mode where the latent code becomes uninformative (the encoder just outputs the prior) because a powerful decoder learns to ignore it while still driving the KL term to zero. Covered in: [vaes.md](../04-generative-models/vaes.md).
- **Prefix caching** — reusing the already-computed KV cache for a shared prompt prefix (system prompt, documents, conversation history) across requests instead of recomputing it. Covered in: [serving-and-batching.md](../06-inference-optimization/serving-and-batching.md).
- **Prior** — an assumed probability distribution over a variable before observing data (e.g., a VAE's assumed standard-normal distribution over latent vectors), used as a reference/target that inference is regularized toward. Covered in: [vaes.md](../04-generative-models/vaes.md).

## Q

- **QK-norm** — normalizing the query and key vectors inside attention before computing scores, used in large transformers to keep attention logits from growing to extreme magnitudes and destabilizing training. Covered in: [regularization-techniques.md](../01-foundations/regularization-techniques.md).
- **Quantization** — reducing the numerical precision used to represent model weights/activations (e.g., from 16-bit to 4-bit), shrinking memory footprint and often speeding up inference at some accuracy cost. Covered in: [quantization.md](../06-inference-optimization/quantization.md).
- **Quantization-aware training (QAT)** — training (or fine-tuning) a model while simulating low-precision arithmetic in the forward pass, so it learns weights that stay accurate after quantization; by 2026 used inside main training pipelines (e.g., Kimi K3 in MXFP4 from SFT onward). Covered in: [quantization.md](../06-inference-optimization/quantization.md).
- **Query, Key, Value (Q/K/V)** — the three learned projections of each position's input in self-attention: the query represents what a position is looking for, the key represents what a position advertises, and the value represents the information a position offers if attended to. Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).

## R

- **Reasoning model** — an LLM trained, mostly with RL on verifiable rewards, to write a long chain of thought before answering; its accuracy improves with more test-time compute (e.g., o1, DeepSeek-R1). Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).
- **Receptive field** — the region of the original input that a given neuron's output is effectively influenced by; grows larger in deeper layers of a CNN. Covered in: [cnn-family.md](../03-deep-learning-architectures/cnn-family.md).
- **ReLU (Rectified Linear Unit)** — the activation function max(0, x); outputs zero for negative inputs and passes positive inputs through unchanged. Standard in CNNs and widely used elsewhere because its gradient doesn't shrink for positive inputs. Covered in: [cnn-family.md](../03-deep-learning-architectures/cnn-family.md).
- **Reparameterization trick** — rewriting a random sample as a deterministic function of learned parameters plus fixed external randomness, so gradients can backpropagate through an otherwise non-differentiable sampling step. Covered in: [vaes.md](../04-generative-models/vaes.md).
- **Residual stream** — the running hidden-state vector that every Transformer layer reads from and adds its output back into via residual connections. Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Reward hacking** — when a policy exploits imperfections in a learned reward model to score highly without actually producing what a human would judge as good output. Covered in: [rlhf-and-alignment.md](../05-training-methodology/rlhf-and-alignment.md).
- **Reward model** — a model trained to predict human preference judgments, used as a fast automated proxy for human feedback during RL training. Covered in: [rlhf-and-alignment.md](../05-training-methodology/rlhf-and-alignment.md).
- **RL environment** — a packaged task, sandbox and automatic grader used to train agentic models with reinforcement learning; a major investment area in 2025-2026. Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).
- **RLVR (RL with verifiable rewards)** — reinforcement learning in which the reward comes from automatically checking correctness (matching a math answer, passing unit tests) rather than from a learned reward model. Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).

## S

- **Sample efficiency** — how much real-world interaction/data an agent or model needs to reach a given level of performance; model-based RL aims to improve this relative to model-free methods. Covered in: [model-based-rl.md](../07-reinforcement-learning/model-based-rl.md).
- **Scaling laws** — empirical power-law relationships between a language model's loss and its parameter count, dataset size, and training compute, used to plan large training runs. Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Score function** — the gradient of the log-probability of a data distribution with respect to the data itself; learning this at multiple noise levels is the basis of score-based generative modeling, closely related to DDPM's noise-prediction objective. Covered in: [diffusion-models.md](../04-generative-models/diffusion-models.md).
- **Self-supervised learning** — training with labels automatically derived from the input data itself (e.g., predicting a masked or next token), rather than requiring human annotation. Covered in: [pretraining-strategies.md](../05-training-methodology/pretraining-strategies.md).
- **Sharding** — splitting a large object (model parameters, gradients, optimizer state) into pieces distributed across multiple devices, so no single device needs to hold the whole thing. Covered in: [distributed-training.md](../05-training-methodology/distributed-training.md).
- **Sliding-window (local) attention** — attention restricted to the most recent W tokens; often interleaved with occasional full (global) attention layers to cut long-context cost. Covered in: [transformer-architecture.md](../03-deep-learning-architectures/transformer-architecture.md).
- **Softmax** — a function converting a vector of raw scores (logits) into a valid probability distribution (all positive, summing to 1) by exponentiating and normalizing. Covered in: [loss-functions.md](../01-foundations/loss-functions.md).
- **SOTA (State of the Art)** — the best publicly reported result on a given benchmark at a given point in time. A moving target, not a fixed method — "SOTA" describes a leaderboard position, not any one algorithm. Covered in: [scope-and-methodology.md](scope-and-methodology.md).
- **Sparse attention (DeepSeek Sparse Attention)** — attention in which each query attends only to a selected subset of past tokens, chosen by a cheap scoring step such as a lightning indexer, rather than to all of them. Covered in: [kv-cache-and-attention-optimization.md](../06-inference-optimization/kv-cache-and-attention-optimization.md).
- **Sparse reward** — an RL setting where feedback is only available at the end of a long sequence of actions (e.g., only when a full LLM response is complete) rather than continuously, making credit assignment harder. Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md).
- **Sparsity** — the fraction of a network's weights that are zero (or removed); pruning increases sparsity to reduce model size. Covered in: [pruning-and-distillation.md](../06-inference-optimization/pruning-and-distillation.md).
- **Stochastic rounding** — rounding a value up or down at random with probability proportional to how close it is to each neighbor, so rounding errors average out rather than accumulating in one direction. Covered in: [pretraining-strategies.md](../05-training-methodology/pretraining-strategies.md).

## T

- **Tabular foundation model (TabPFN)** — a Transformer pretrained on millions of synthetic tables that predicts on a new small table in one forward pass via in-context learning, with no training on that table (TabPFN v2, Nature 2025). Covered in: [ensemble-methods.md](../02-classical-ml/ensemble-methods.md).
- **Temperature** — a scalar dividing logits before softmax during sampling; below 1 sharpens (more deterministic) a model's output distribution, above 1 flattens it (more random/diverse). Covered in: [autoregressive-generation.md](../04-generative-models/autoregressive-generation.md).
- **Temporal-difference (TD) error** — in RL, the gap between a value estimate and a better "target" estimate (reward plus discounted next-state value); the signal that drives Q-learning and value-model updates. Covered in: [value-based-methods.md](../07-reinforcement-learning/value-based-methods.md).
- **Test-time compute** — computation spent at inference time (e.g., generating longer intermediate reasoning) to improve output quality, as a scaling axis distinct from pretraining compute; established as a practical scaling axis by reasoning models (o1, 2024; DeepSeek-R1, 2025). Covered in: [rl-for-llms.md](../07-reinforcement-learning/rl-for-llms.md); see also [long-term-outlook.md](../09-roadmaps/long-term-outlook.md).
- **Test-time training** — updating a subset of model parameters ("fast weights") during inference on the current input; an early research direction toward continual learning. Covered in: [long-term-outlook.md](../09-roadmaps/long-term-outlook.md).
- **Token** — a chunk of text (often a word or sub-word piece) that a language model treats as a single unit of input/output. Covered in: [autoregressive-generation.md](../04-generative-models/autoregressive-generation.md).
- **Tokenizer / BPE (Byte-Pair Encoding)** — the component (and dominant algorithm) that converts raw text into the fixed subword vocabulary a model consumes, by greedily merging frequent adjacent pairs into single tokens. Covered in: [pretraining-strategies.md](../05-training-methodology/pretraining-strategies.md).

## U

- **Underfitting** — when a model is too simple or undertrained to capture the real patterns in the training data, performing poorly on both training and new data. Contrast with overfitting. Covered in: [regularization-techniques.md](../01-foundations/regularization-techniques.md).

## V

- **Value model / critic** — in RL, a learned estimator of how good a state (or state-action) is in terms of expected future reward; used by actor-critic methods and PPO, and removed by GRPO. Covered in: [policy-gradient-methods.md](../07-reinforcement-learning/policy-gradient-methods.md).
- **VQ-VAE (Vector-Quantized VAE)** — a VAE variant with a discrete latent (each latent position is snapped to the nearest entry in a learned codebook), enabling images/audio to be modeled as token sequences by autoregressive Transformers. Covered in: [vaes.md](../04-generative-models/vaes.md).

## W

- **Warmup** — starting training with a small learning rate and ramping it up over the first fraction of steps, to avoid instability while gradient/variance estimates are still noisy. Covered in: [optimization-algorithms.md](../01-foundations/optimization-algorithms.md).
- **World model** — a learned or given representation of how an environment evolves (next state and reward given current state and action), used for planning or generating simulated experience; recent examples range from Dreamer (agents trained inside a learned world model) to Genie 3/4 (real-time, navigable generated worlds). Covered in: [model-based-rl.md](../07-reinforcement-learning/model-based-rl.md).
- **WSD (Warmup-Stable-Decay) schedule** — a learning-rate schedule that warms up, holds a constant high rate for most of training, then decays sharply at the end; convenient when the total training length isn't fixed in advance. Covered in: [optimization-algorithms.md](../01-foundations/optimization-algorithms.md).

## Z

- **Zero-shot (learning/prompting)** — asking a model to perform a task it was never given explicit examples of at inference time, relying entirely on what it learned during training/pretraining. Contrast with few-shot. Covered in: [scope-and-methodology.md](scope-and-methodology.md).

---

*(Additional terms are appended here as each subsequent file in the build is written.)*
