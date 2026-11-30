import pytest
import torch
import torch.nn as nn
from src.llm.config import GPTConfig
from src.llm.model import GPTLanguageModel
from src.llm.simpo import (
    compute_length_normalized_logp,
    compute_simpo_loss,
    run_simpo_training_step,
    SimPOTrainer
)


def test_simpo_length_normalized_logp():
    config = GPTConfig(n_layer=2, n_head=2, n_embd=32, vocab_size=50, block_size=20)
    model = GPTLanguageModel(config)
    model.eval()

    # Input: 2 sequences of length 10
    input_ids = torch.randint(1, 50, (2, 10))
    target_ids = input_ids.clone()
    prompt_len = 4
    target_ids[:, :prompt_len] = -100 # Mask prompt tokens

    with torch.no_grad():
        avg_logp, sum_logp, sft_loss = compute_length_normalized_logp(model, input_ids, target_ids)

    # 10 tokens total, 1 shifted off for causal target, 4 masked prompt -> 6 active target tokens
    active_tokens = (10 - 1) - (prompt_len - 1)
    assert avg_logp.shape == (2,)
    assert sum_logp.shape == (2,)
    assert sft_loss.shape == (2,)

    # Log probabilities must be negative or zero
    assert torch.all(avg_logp <= 0.0)
    assert torch.all(sum_logp <= 0.0)

    # Verify length normalization relationship
    assert torch.allclose(sum_logp, avg_logp * active_tokens, atol=1e-5)
    # SFT loss should be equal to -avg_logp
    assert torch.allclose(sft_loss, -avg_logp, atol=1e-5)


def test_simpo_loss_computation_and_margin():
    config = GPTConfig(n_layer=2, n_head=2, n_embd=32, vocab_size=50, block_size=20)
    model = GPTLanguageModel(config)
    model.eval()

    chosen_ids = torch.randint(1, 50, (2, 12))
    chosen_targets = chosen_ids.clone()
    chosen_targets[:, :4] = -100

    rejected_ids = torch.randint(1, 50, (2, 12))
    rejected_targets = rejected_ids.clone()
    rejected_targets[:, :4] = -100

    # 1. Loss with margin gamma = 0.5
    loss_margin, metrics_margin = compute_simpo_loss(
        model, chosen_ids, chosen_targets, rejected_ids, rejected_targets,
        beta=2.0, gamma=0.5
    )

    # 2. Loss without margin gamma = 0.0
    loss_no_margin, metrics_no_margin = compute_simpo_loss(
        model, chosen_ids, chosen_targets, rejected_ids, rejected_targets,
        beta=2.0, gamma=0.0
    )

    assert torch.isfinite(loss_margin)
    assert torch.isfinite(loss_no_margin)
    
    # Adding a positive target margin gamma > 0 strictly increases the Bradley-Terry loss
    # because -log(sigma(Delta - gamma)) > -log(sigma(Delta))
    assert loss_margin.item() > loss_no_margin.item()

    assert "chosen_reward" in metrics_margin
    assert "rejected_reward" in metrics_margin
    assert "reward_margin" in metrics_margin
    assert "accuracy" in metrics_margin
    assert "margin_accuracy" in metrics_margin


def test_simpo_training_step_and_gradients():
    config = GPTConfig(n_layer=2, n_head=2, n_embd=32, vocab_size=50, block_size=20)
    model = GPTLanguageModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    chosen_ids = torch.randint(1, 50, (2, 10))
    chosen_targets = chosen_ids.clone()
    chosen_targets[:, :3] = -100

    rejected_ids = torch.randint(1, 50, (2, 10))
    rejected_targets = rejected_ids.clone()
    rejected_targets[:, :3] = -100

    # Store initial parameter
    orig_param = next(model.parameters()).clone()

    metrics = run_simpo_training_step(
        model=model,
        optimizer=optimizer,
        chosen_ids=chosen_ids,
        chosen_targets=chosen_targets,
        rejected_ids=rejected_ids,
        rejected_targets=rejected_targets,
        beta=2.0,
        gamma=0.5,
        sft_weight=0.1
    )

    # Verify parameter updated
    updated_param = next(model.parameters())
    assert not torch.allclose(orig_param, updated_param)

    assert "loss" in metrics
    assert "simpo_loss" in metrics
    assert "sft_loss" in metrics
    assert "grad_norm" in metrics
    assert metrics["loss"] > 0.0


def test_simpo_trainer_and_evaluate():
    config = GPTConfig(n_layer=2, n_head=2, n_embd=32, vocab_size=50, block_size=20)
    model = GPTLanguageModel(config)

    trainer = SimPOTrainer(
        model=model,
        lr=1e-4,
        beta=2.0,
        gamma=0.5,
        sft_weight=0.0
    )

    chosen_ids = torch.randint(1, 50, (2, 10))
    chosen_targets = chosen_ids.clone()
    chosen_targets[:, :3] = -100

    rejected_ids = torch.randint(1, 50, (2, 10))
    rejected_targets = rejected_ids.clone()
    rejected_targets[:, :3] = -100

    # Train step
    train_metrics = trainer.train_step(
        chosen_ids=chosen_ids,
        chosen_targets=chosen_targets,
        rejected_ids=rejected_ids,
        rejected_targets=rejected_targets
    )
    assert "loss" in train_metrics

    # Eval step
    eval_metrics = trainer.evaluate(
        chosen_ids=chosen_ids,
        chosen_targets=chosen_targets,
        rejected_ids=rejected_ids,
        rejected_targets=rejected_targets
    )
    assert "loss" in eval_metrics
    assert eval_metrics["loss"] > 0.0
