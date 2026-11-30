# Project Roadmap: Next Level LLM

Your current implementation is a solid "Vanilla GPT" (similar to GPT-2). To take this project to the next level (modern Open LLaMA style), we can improve three key areas: **Architecture**, **Engineering**, and **Inference**.

## Level 1: Architectural Modernization ("Llama-fication") ✅ COMPLETED

Modern LLMs have moved away from the original GPT-2 architecture in several ways to improve stability and performance.

### 1. RMSNorm (Root Mean Square Normalization) ✅
**Why:** Replaces LayerNorm. It's simpler, faster, and more numerically stable. Used in Llama, Gopher, Chinchilla.
**Status:** ✅ Implemented in `model.py`

### 2. Rotary Positional Embeddings (RoPE) ✅
**Why:** Replaces absolute learned positional embeddings. RoPE encodes relative positions better, allowing the model to generalize to sequence lengths longer than it was trained on.
**Status:** ✅ Implemented with precomputed frequencies

### 3. SwiGLU Activation ✅
**Why:** Replaces ReLU or GeLU. It consistently yields better performance for the same compute budget.
**Status:** ✅ Implemented in `FeedForward` module

### 4. Grouped Query Attention (GQA) ✅
**Why:** Reduces memory bandwidth usage during inference. It's a middle ground between Multi-Head (MHA) and Multi-Query (MQA).
**Status:** ✅ Activated with `n_kv_head=2` — 4 query heads share 2 KV heads (50% KV memory reduction). Verified by `test_gqa.py`.

---

## Level 2: Scalable Engineering ✅ COMPLETED

Your current `bigram.py` does everything in one file. Real-world projects need modularity and efficiency.

### 1. Modularity & Refactoring ✅
**Status:** ✅ Separated into `model.py`, `train.py`, `config.py`, `generate.py`

### 2. Efficient Data Loading (`numpy.memmap`) ✅
**Status:** ✅ Pre-tokenized dataset into binary files with BPE tokenization

### 3. Mixed Precision Training ✅
**Status:** ✅ Integrated `torch.amp` and `GradScaler` for 2-3x faster training

---

## Level 3: Inference Optimization ✅ COMPLETED

Making the model generate text faster and smarter.

### 1. KV Optimization (Key-Value Cache) ✅
**Status:** ✅ Implemented KV cache for O(N) generation instead of O(N²)

### 2. Sampling Strategies ✅
**Status:** ✅ Implemented Temperature, Top-k, Top-p (Nucleus), and Repetition Penalty

---

## Level 4: Training Improvements ✅ COMPLETED

### 1. Learning Rate Scheduling ✅
**Status:** ✅ Cosine decay with linear warmup

### 2. Gradient Clipping ✅
**Status:** ✅ Prevents gradient explosions

### 3. Weight Decay ✅
**Status:** ✅ Better generalization with AdamW

### 4. Model Checkpointing ✅
**Status:** ✅ Saves best model based on validation loss

### 5. Perplexity Tracking ✅
**Status:** ✅ Tracks both loss and perplexity metrics

---

## 🚀 Next Steps: Scaling Up

### 1. Train Larger Model ✅
- Scaled to: `n_layer=8`, `n_embd=256`, `n_head=8`, `n_kv_head=4`, `block_size=128`
- Training config: `max_iters=5000`, `batch_size=32`, `warmup_iters=200`

### 2. Implement GQA (Grouped Query Attention) ✅
- Activated with `n_kv_head=4` (50% KV memory reduction)
- Verified by `test_gqa.py`

### 3. Advanced Features
- ✅ Flash Attention implementation using PyTorch SDPA (faster memory-efficient attention computation)
- ✅ Model parallelism for multi-GPU training
- ✅ Quantization for deployment

---

## Level 5: Alignment & Advanced Inference ✅ COMPLETED

### 1. Direct & Odds Ratio Preference Optimization (DPO/ORPO) ✅
- Implemented `train_dpo.py`! Much simpler to implement and more robust than RLHF using a Chosen/Rejected preference pipeline.
- ✅ Implemented `train_orpo.py`! A modern, reference-model-free alternative to DPO that combines supervised fine-tuning with odds ratio penalties, saving ~50% VRAM.

### 2. Speculative Decoding ✅
- Implemented `speculative_decode.py`! Predicts sequences using a tiny draft model and validates them in massive parallel batches via the large target model for 2-3x generation speedups.
- ✅ Trained a dedicated draft model via `scripts/train_draft.py` to make speculative decoding effective.

---

## Level 6: Deployment & Applications (Proposed Next Steps) ✅ COMPLETED

Since the core training and inference are complete, the next steps focus on serving the model and building applications.

### 1. REST API serving with FastAPI ✅
- ✅ Expose the model generation via a `/generate` endpoint
- ✅ Load model in memory for fast inference

### 2. Conversational Chat UI ✅
- ✅ Enhance or build a new Streamlit frontend for continuous chat with history
- ✅ UI has configurable generation parameters

### 3. Instruction Fine-Tuning (SFT) & LoRA ✅
- ✅ Added parameter-efficient fine-tuning (PEFT/LoRA) to efficiently adapt the base model
- ✅ Prepared an instruction chat dataset (Alpaca)

### 4. ONNX / GGUF Export ✅
- ✅ Exported the PyTorch model to ONNX for fast inference on edge devices

---

## 🚀 Level 7: The Frontier (Proposed Next Steps)

Now that the core LLM, fine-tuning pipeline, and deployment are complete, the project can expand into cutting-edge AI capabilities. Here are several exciting paths we can take next:

### Path A: Multimodal Vision-Language Model (VLM) ✅
- **Goal:** Give the model "eyes" by integrating an image encoder.
- **Tasks:** ✅ Implemented `llm.vlm.VLM` bridging a dummy vision encoder to the LLM's embedding space in `src/llm/vlm.py`.

### Path B: Tool Use & Function Calling (Agentic LLM) ✅
- **Goal:** Turn the model from a passive text generator into an active agent.
- **Tasks:** ✅ Implemented `Agent` class and a ReAct loop. Integrated functional tools like Calculator (eval) and Wikipedia Search API in `agent_chat.py`.

### Path C: Retrieval-Augmented Generation (RAG) ✅
- **Goal:** Enable the model to read external documents and answer questions using proprietary or up-to-date data.
- **Tasks:** ✅ Integrated `faiss-cpu` and `sentence-transformers`, implemented `TextChunker` and `VectorStore`, and created the `chat_rag.py` pipeline for context-augmented generation.

### Path D: Next-Gen Architecture (Mamba/SSM) ✅
- **Goal:** Explore alternatives to the standard Transformer attention mechanism.
- **Tasks:** ✅ Implemented `llm.mamba.MambaLanguageModel` demonstrating an SSM block with linear time complexity scaling in `src/llm/mamba.py`.

### Path E: Automated Benchmarking & Eval Suite ✅
- **Goal:** Scientifically measure the model's intelligence and track regressions.
- **Tasks:** ✅ Integrated standard benchmarks (PIQA, MMLU, ARC Challenge, TruthfulQA) in `scripts/eval/run_evals.py` to automatically evaluate the model's capabilities.

---

## 🚀 Level 8: Reasoning & Reinforcement Learning (DeepSeek-R1 GRPO) ✅ COMPLETED

The modern frontier of LLM development shifts focus from pure pretraining to post-training reinforcement learning that incentivizes long-form reasoning, reflection, and test-time compute.

### 1. Group Relative Policy Optimization (GRPO) ✅
- **Why:** Replaces traditional PPO by eliminating the memory-hungry Critic/Value model. Instead, it computes relative baselines across a group of sampled rollouts for each prompt:
  $$A_i = \frac{R_i - \text{mean}(\{R_1, \dots, R_G\})}{\text{std}(\{R_1, \dots, R_G\}) + \epsilon}$$
- **Status:** ✅ Implemented in `src/llm/grpo.py` and `train_grpo.py` with unit tests in `tests/test_grpo.py`.

### 2. Multi-Objective Rule-Based Reward Verifiers ✅
- **Format Verifier:** Rewards structured reasoning using `<think>...</think><answer>...</answer>` tags.
- **Accuracy Verifier:** Compares extracted final answers against exact or numeric ground truth without a trained reward model.
- **Reasoning Length Verifier:** Encourages exploratory thinking while penalizing empty or runaway generation loops.

### 3. Clipped Surrogate Objective with Schulman KL Penalty ✅
- Optimized with per-token probability ratios $\frac{\pi_\theta(x_t)}{\pi_{\text{old}}(x_t)}$, PPO-style clipping bounds $[1-\epsilon, 1+\epsilon]$, and unbiased per-token KL divergence regularization against a frozen reference model.

---

## 🚀 Level 9: Test-Time Compute (TTC) & Reasoning Search (o1 / DeepSeek-R1 Style) ✅ COMPLETED

Modern frontier LLMs scale reasoning capabilities not just through parameters or training data, but by dynamically allocating compute at test time via search, process verification, self-consistency, and iterative self-correction.

### 1. Process Supervision & Step-Level Verifier (PRM) ✅
- **Why:** Outcome supervision rewards only the final result, allowing hallucinations in intermediate reasoning steps to go unpenalized. Process Reward Models (PRMs) evaluate each discrete thought step $s_t$.
- **Features:**
  - Automated step parsing (`ReasoningStepParser`) across explicit labels ('Step 1:'), numbered bullets, or semantic paragraphs.
  - Step-level mathematical/arithmetic verification ($X \text{ op } Y = Z$) checking intermediate operations.
  - Constructive self-doubt & reflection detection (rewards active error checking and backtracking).
  - Loop and repetition penalties (detects degenerate or duplicate deductive loops).
- **Status:** ✅ Implemented in `src/llm/reasoning_search.py` (`ProcessRewardModel`, `ReasoningStepParser`).

### 2. Best-of-N Search with Outcome & Step Verifiers ✅
- **Why:** Explores $N$ diverse stochastic rollouts for each prompt and ranks them using composite process and format reward scores to surface the highest quality reasoning chain.
- **Status:** ✅ Implemented in `src/llm/reasoning_search.py` (`BestOfNSearcher`).

### 3. Self-Consistency with Confidence-Weighted Majority Voting ✅
- **Why:** Standard majority voting treats every rollout equally regardless of logical rigor. Confidence-weighted majority voting weights each candidate's vote by its cumulative PRM score and format validity.
- **Status:** ✅ Implemented in `src/llm/reasoning_search.py` (`MajorityVotingAggregator`).

### 4. Self-Correction & Refinement Loop ✅
- **Why:** When reasoning errors or low verification scores are detected, the critic engine synthesizes an actionable feedback prompt to guide the model into correcting its own mistakes.
- **Status:** ✅ Implemented in `src/llm/reasoning_search.py` (`SelfCorrectionEngine`).

### 5. Tree-of-Thoughts / Step-Level Beam Search ✅
- **Why:** Explores a tree of thoughts step-by-step, pruning flawed branches early to maximize compute efficiency.
- **Status:** ✅ Implemented in `src/llm/reasoning_search.py` (`TreeOfThoughtsSearcher`).
- **Interactive CLI & Benchmarks:** ✅ Demonstrated in `scripts/test_time_compute.py` and validated by `tests/test_reasoning_search.py`.

---

## 🚀 Level 10: Simple Preference Optimization (SimPO) ✅ COMPLETED

The modern preference alignment frontier (ICML 2024 / NeurIPS 2024) overcomes the dual shortcomings of DPO (memory-heavy reference model and severe length bias) and ORPO (lack of an explicit probability target margin).

### 1. Length-Normalized Implicit Reward Function ✅
- **Why:** DPO computes sequence log probabilities as an unnormalized sum $\sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})$, which inherently rewards overly verbose, rambling completions (length exploitation).
- **Formulation:** SimPO directly aligns the implicit reward with average token log-likelihood:
  $$r_{\text{SimPO}}(x, y) = \frac{\beta}{|y|} \sum_{i=1}^{|y|} \log \pi_\theta(y_i \mid x, y_{<i})$$
- **Status:** ✅ Implemented in `src/llm/simpo.py` and `train_simpo.py`.

### 2. Target Reward Margin Penalty ($\gamma$) ✅
- **Why:** Standard preference optimization can reach zero loss gradients even when chosen and rejected completions remain insufficiently separated in reward space.
- **Formulation:** Incorporates an explicit target margin parameter $\gamma > 0$:
  $$\mathcal{L}_{\text{SimPO}} = - \mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( r_{\text{SimPO}}(x, y_w) - r_{\text{SimPO}}(x, y_l) - \gamma \right) \right]$$
- **Status:** ✅ Implemented in `src/llm/simpo.py` with margin accuracy tracking.

### 3. Complete Reference-Model-Free Operation ✅
- **Why:** DPO requires maintaining a frozen duplicate of the policy in GPU VRAM ($\pi_{\text{ref}}$). SimPO eliminates the reference model entirely, cutting memory usage by 50% while achieving higher AlpacaEval 2 and Arena-Hard win rates.
- **Status:** ✅ Validated in `tests/test_simpo.py` and demonstrated in `train_simpo.py`.


