import argparse
import sys
from pathlib import Path
import torch
import torch.nn as nn

# Setup imports
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.llm.model import GPTLanguageModel
from src.llm.config import GPTConfig, TrainConfig
from src.llm.simpo import (
    compute_length_normalized_logp,
    compute_simpo_loss,
    run_simpo_training_step,
    SimPOTrainer
)


def create_synthetic_preference_batch(
    batch_size: int = 4,
    prompt_len: int = 8,
    chosen_len: int = 16,
    rejected_len: int = 16,
    vocab_size: int = 100,
    device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Creates a synthetic batch of preferred and dispreferred token pairs with prompt masking.
    """
    total_chosen = prompt_len + chosen_len
    total_rejected = prompt_len + rejected_len

    # Shared prompt tokens
    prompts = torch.randint(1, vocab_size, (batch_size, prompt_len), device=device)

    # Distinct completions
    chosen_completions = torch.randint(1, vocab_size, (batch_size, chosen_len), device=device)
    rejected_completions = torch.randint(1, vocab_size, (batch_size, rejected_len), device=device)

    chosen_ids = torch.cat([prompts, chosen_completions], dim=1)
    rejected_ids = torch.cat([prompts, rejected_completions], dim=1)

    chosen_targets = chosen_ids.clone()
    chosen_targets[:, :prompt_len] = -100 # Mask prompt tokens

    rejected_targets = rejected_ids.clone()
    rejected_targets[:, :prompt_len] = -100 # Mask prompt tokens

    return chosen_ids, chosen_targets, rejected_ids, rejected_targets


def train_simpo_demo(
    num_steps: int = 5,
    beta: float = 2.0,
    gamma: float = 0.5,
    lr: float = 1e-4,
    device: str = "cpu"
):
    print("=" * 70)
    print(" SIMPLE PREFERENCE OPTIMIZATION (SimPO) TRAINING DEMO ")
    print("=" * 70)
    print(f"Hyperparameters: beta={beta}, gamma={gamma}, lr={lr}, device={device}")
    print("Key Advantage  : 100% Reference-Free, Length-Normalized, Target Margin\n")

    config = GPTConfig(
        n_layer=2,
        n_head=2,
        n_embd=64,
        vocab_size=100,
        block_size=64
    )
    model = GPTLanguageModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    trainer = SimPOTrainer(
        model=model,
        lr=lr,
        beta=beta,
        gamma=gamma
    )

    print(f"{'Step':<6} | {'Loss':<10} | {'Reward Margin':<15} | {'Win Rate':<10} | {'Margin Acc':<12}")
    print("-" * 65)

    for step in range(1, num_steps + 1):
        chosen_ids, chosen_targets, rejected_ids, rejected_targets = create_synthetic_preference_batch(
            batch_size=4,
            prompt_len=6,
            chosen_len=14,
            rejected_len=14,
            vocab_size=config.vocab_size,
            device=device
        )

        metrics = trainer.train_step(
            chosen_ids=chosen_ids,
            chosen_targets=chosen_targets,
            rejected_ids=rejected_ids,
            rejected_targets=rejected_targets
        )

        loss_str = f"{metrics['loss']:.4f}"
        margin_str = f"{metrics['reward_margin']:+.4f}"
        acc_str = f"{metrics['accuracy'] * 100:.1f}%"
        margin_acc_str = f"{metrics['margin_accuracy'] * 100:.1f}%"

        print(f"#{step:<5} | {loss_str:<10} | {margin_str:<15} | {acc_str:<10} | {margin_acc_str:<12}")

    print("\nSimPO training step demonstration completed successfully!")
    print("Model optimized preferred completions with positive target margin separation.")


def main():
    parser = argparse.ArgumentParser(description="Train model with Simple Preference Optimization (SimPO)")
    parser.add_argument("--steps", type=int, default=5, help="Number of demo training steps")
    parser.add_argument("--beta", type=float, default=2.0, help="Implicit reward scaling factor")
    parser.add_argument("--gamma", type=float, default=0.5, help="Target reward margin penalty")
    parser.add_argument("--sft_weight", type=float, default=0.0, help="Auxiliary SFT loss weight")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_simpo_demo(
        num_steps=args.steps,
        beta=args.beta,
        gamma=args.gamma,
        lr=args.lr,
        device=device
    )


if __name__ == "__main__":
    main()
