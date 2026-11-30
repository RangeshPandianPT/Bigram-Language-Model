# Llama-from-Scratch

A pedagogical implementation of a modern Large Language Model (LLM) architecture, evolving from a simple GPT-2 style baseline to a Llama 2/3 style model.

## 🚀 Project Goal
To understand modern LLM internals by building them from scratch in PyTorch. This project bridges the gap between basic transformer tutorials (like Andrej Karpathy's `nanogpt`) and production-grade architectures like Llama 3.

## ✨ Key Features (Implemented)

### 🏗️ Architecture ("Llama-fication" & "Mixtral-style")
- **RMSNorm** (Root Mean Square Normalization): Replaces LayerNorm for better stability and performance.
- **RoPE** (Rotary Positional Embeddings): Replaces absolute positional embeddings for better generalization to longer sequences.
- **SwiGLU** (SiLU Gated Linear Unit): A more powerful activation function in the FeedForward network.
- **Grouped Query Attention (GQA)**: Optimizes inference memory by sharing Key/Value heads across multiple Query heads (Llama 2/3 style).
- **Mistral Sliding Window Attention (SWA)**: Restricts attention to local window for massive memory reduction.
- **Mixture of Experts (MoE)**: Sparse routing mechanism for drastically increasing parameter count with constant compute (Mixtral 8x-style).

### 🛠️ Engineering
- **Modular Codebase**: Separated into `config.py`, `model.py`, `train.py`, `tokenizer.py`.
- **Distributed Data Parallel (DDP)**: Training scale-up across multiple GPUs using PyTorch DDP.
- **Mixed Precision Training**: Implemented via `torch.amp` for faster training on modern GPUs.
- **KV Cache**: Efficient O(N) generation inference.
- **Token Streaming**: Dynamic text generation streaming in the Gradio web UI.
- **Efficient Data Loading**: Uses `numpy.memmap` for handling datasets larger than RAM.

### 🧠 Tokenization
- Uses a custom BPE (Byte Pair Encoding) tokenizer trained on the dataset.
- Optional **TiktokenWrapper** for complete compatibility with OpenAI and Llama-3 massive vocabularies.

### 🚀 Fine-Tuning, Alignment & Reasoning
- **LoRA (Low-Rank Adaptation)**: Parameter-efficient fine-tuning script (`train_lora.py`) freezing base weights and injecting rank-decomposed matrices.
- **Preference Alignment (DPO / ORPO / SimPO)**: Scripts (`train_dpo.py`, `train_orpo.py`, `train_simpo.py`) to align models with human preferences using Direct Preference Optimization, Odds Ratio Preference Optimization, or the state-of-the-art reference-free **Simple Preference Optimization (SimPO)** with length-normalized rewards and target margins $\gamma$.
- **Reasoning Post-Training (DeepSeek-R1 GRPO)**: Reinforcement learning script (`train_grpo.py`) and module (`src/llm/grpo.py`) implementing Group Relative Policy Optimization. Replaces PPO's critic network with group-normalized advantages and rule-based verifiers (format `<think>`, accuracy, length).
- **Test-Time Compute & Reasoning Search (o1 / DeepSeek-R1 style)**: Test-time compute scaling engine (`src/llm/reasoning_search.py`) and CLI runner (`scripts/test_time_compute.py`) featuring step-level Process Reward Models (PRMs), Best-of-N rollout selection, PRM confidence-weighted majority voting, iterative self-correction loops, and Tree-of-Thoughts beam search.
- **ONNX Export**: Script (`export_onnx.py`) to export the PyTorch model for efficient cross-platform and edge device inference.

## 📂 File Structure

| File | Purpose |
| --- | --- |
| `model.py` | Core Transformer: RMSNorm, RoPE, GQA, SwiGLU, KV Cache, MoE, MLA |
| `train.py` | Training loop with AMP, LR scheduling, gradient clipping |
| `train_simpo.py` | Reference-model-free Simple Preference Optimization (SimPO) with target margin |
| `train_grpo.py` | DeepSeek-R1 style Group Relative Policy Optimization for reasoning |
| `train_orpo.py` | Reference-model-free Odds Ratio Preference Optimization |
| `train_dpo.py` | Direct Preference Optimization pipeline |
| `src/llm/simpo.py` | SimPO loss, length-normalized log-likelihood, and reward margin engine |
| `src/llm/reasoning_search.py` | Test-time compute engine: PRM, Best-of-N, Self-Correction, Tree-of-Thoughts |
| `config.py` | GPTConfig, TrainConfig, SamplingConfig dataclasses |
| `generate.py` | CLI inference with advanced sampling |
| `app.py` | 🌐 Gradio web demo |
| `tokenizer.py` | BPE tokenizer wrapper |
| `prepare_data.py` | Tokenizes raw text → `train.bin` / `val.bin` |
| `prepare_dpo_data.py` | Fetches Anthropic HH-RLHF dataset for alignment |
| `test_gqa.py` | GQA unit tests (KV param reduction + output shape) |

## ⚡ Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data
```bash
python prepare_data.py
```

### 3. Train
```bash
python train.py
```

### 4. Generate Text (CLI)
```bash
python generate.py
```

### 5. Test-Time Compute & Reasoning Search (CLI)
```bash
python scripts/test_time_compute.py --problem_idx 0 --n_samples 4
```

## 🌐 Web Demo

Launch an interactive web interface to generate text with live parameter controls:

```bash
python app.py
```

Then open [http://localhost:7860](http://localhost:7860) in your browser.

**Demo controls:**

| Control | Description |
| --- | --- |
| 🌡️ Temperature | Creativity/randomness (0.1 = focused, 2.0 = wild) |
| 🔝 Top-K | Keep only the top K most likely tokens |
| 🎯 Top-P | Nucleus sampling — smallest set with cumulative prob ≥ P |
| 🔁 Repetition Penalty | Discourages repeating tokens |
| 📏 Max New Tokens | How many tokens to generate |

## 🧪 Testing & Evaluation

```bash
pytest tests/test_simpo.py            # Simple Preference Optimization (SimPO) loss, margin & step
pytest tests/test_reasoning_search.py # Test-time compute: PRM scoring, Best-of-N, voting & self-correction
pytest tests/test_grpo.py             # DeepSeek-R1 GRPO loss, advantage normalization & rewards
pytest tests/test_orpo.py             # Odds Ratio Preference Optimization loss & step
pytest tests/test_dpo.py              # Direct Preference Optimization loss & gradients
pytest tests/test_gqa.py              # GQA correctness: KV param reduction + output shape
pytest tests/test_kv_cache.py         # KV Cache: verify cached == uncached outputs + speedup
```

### Model Benchmarks
Run standard zero-shot / few-shot evaluations to measure reasoning:
```bash
python scripts/eval/run_evals.py --tasks piqa,arc,truthfulqa,mmlu
```

## 📜 License
MIT
