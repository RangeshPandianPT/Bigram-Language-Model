import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional, Any

from .config import GPTConfig, TrainConfig
from .model import GPTLanguageModel


def compute_length_normalized_logp(
    model: nn.Module,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes length-normalized average per-token log-probability, unnormalized sum log-probability,
    and cross-entropy loss over non-masked target tokens (-100 ignored).

    Args:
        model: Autoregressive language model
        input_ids: (B, T) Input token IDs
        target_ids: (B, T) Target token IDs with prompt tokens set to -100

    Returns:
        avg_logp: (B,) Average log-probability per completion token: 1/|y| * sum(log pi(y_t))
        sum_logp: (B,) Total unnormalized log-probability: sum(log pi(y_t))
        sft_loss: (B,) Average cross-entropy loss per sequence
    """
    logits, _, _ = model(input_ids) # (B, T, V)
    log_probs = F.log_softmax(logits, dim=-1) # (B, T, V)

    # Shift logits and targets for causal next-token log probability
    shift_log_probs = log_probs[:, :-1, :].contiguous() # (B, T-1, V)
    shift_targets = target_ids[:, 1:].contiguous()       # (B, T-1)

    mask = (shift_targets != -100) # (B, T-1)
    safe_targets = shift_targets.clone()
    safe_targets[~mask] = 0

    per_token_logps = torch.gather(shift_log_probs, dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1) # (B, T-1)
    per_token_logps = per_token_logps * mask.float()

    lengths = mask.float().sum(dim=-1).clamp(min=1.0) # (B,)
    sum_logp = per_token_logps.sum(dim=-1)            # (B,)
    avg_logp = sum_logp / lengths                     # (B,)

    # SFT Cross-Entropy loss per sequence (-1 * avg_logp)
    sft_loss = -avg_logp

    return avg_logp, sum_logp, sft_loss


def compute_simpo_loss(
    model: nn.Module,
    chosen_ids: torch.Tensor,
    chosen_targets: torch.Tensor,
    rejected_ids: torch.Tensor,
    rejected_targets: torch.Tensor,
    beta: float = 2.0,
    gamma: float = 0.5,
    sft_weight: float = 0.0
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Simple Preference Optimization (SimPO) Loss (ICML 2024 / NeurIPS 2024).

    SimPO directly aligns the policy without a reference model by:
    1. Using length-normalized average log-likelihood as the implicit reward:
       r_SimPO(x, y) = (beta / |y|) * sum_t log pi_theta(y_t | x, y_<t)
    2. Enforcing a target reward margin gamma > 0 between chosen and rejected completions:
       L_SimPO = - E [ log sigma( r_SimPO(x, y_w) - r_SimPO(x, y_l) - gamma ) ]
    3. Optionally regularizing with an SFT loss on preferred completions:
       L_total = L_SimPO + sft_weight * L_SFT(y_w)

    Args:
        model: Policy model being optimized
        chosen_ids: (B, T_c) Token IDs for preferred sequence
        chosen_targets: (B, T_c) Target IDs (-100 for prompt tokens)
        rejected_ids: (B, T_r) Token IDs for dispreferred sequence
        rejected_targets: (B, T_r) Target IDs (-100 for prompt tokens)
        beta: Scaling temperature for implicit reward (typically 2.0 - 2.5)
        gamma: Target reward margin penalty (typically 0.5 - 1.4)
        sft_weight: Optional auxiliary SFT loss coefficient (default: 0.0)

    Returns:
        loss: Scalar loss tensor with active gradients
        metrics: Dictionary of diagnostic statistics (rewards, margins, win rate)
    """
    chosen_avg_logp, chosen_sum_logp, chosen_sft_loss = compute_length_normalized_logp(
        model, chosen_ids, chosen_targets
    )
    rejected_avg_logp, rejected_sum_logp, _ = compute_length_normalized_logp(
        model, rejected_ids, rejected_targets
    )

    # Compute implicit rewards: r(x, y) = beta * avg_log_prob
    chosen_rewards = beta * chosen_avg_logp     # (B,)
    rejected_rewards = beta * rejected_avg_logp # (B,)

    # Reward difference with target margin: Delta_r - gamma
    reward_margins = chosen_rewards - rejected_rewards # (B,)
    logits = reward_margins - gamma                    # (B,)

    # SimPO preference loss: -log(sigmoid(Delta_r - gamma))
    simpo_loss = -F.logsigmoid(logits).mean()

    # Total loss with optional SFT regularization
    total_loss = simpo_loss
    if sft_weight > 0.0:
        total_loss = total_loss + sft_weight * chosen_sft_loss.mean()

    # Diagnostic statistics
    with torch.no_grad():
        accuracy = (reward_margins > 0.0).float().mean().item()
        margin_accuracy = (reward_margins > gamma).float().mean().item()

    metrics = {
        "loss": total_loss.item(),
        "simpo_loss": simpo_loss.item(),
        "chosen_reward": chosen_rewards.mean().item(),
        "rejected_reward": rejected_rewards.mean().item(),
        "reward_margin": reward_margins.mean().item(),
        "accuracy": accuracy,
        "margin_accuracy": margin_accuracy,
        "chosen_avg_logp": chosen_avg_logp.mean().item(),
        "rejected_avg_logp": rejected_avg_logp.mean().item(),
    }
    if sft_weight > 0.0:
        metrics["sft_loss"] = chosen_sft_loss.mean().item()

    return total_loss, metrics


def run_simpo_training_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    chosen_ids: torch.Tensor,
    chosen_targets: torch.Tensor,
    rejected_ids: torch.Tensor,
    rejected_targets: torch.Tensor,
    beta: float = 2.0,
    gamma: float = 0.5,
    sft_weight: float = 0.0,
    max_grad_norm: float = 1.0
) -> Dict[str, float]:
    """
    Executes a single forward and backward optimization step for SimPO.
    """
    model.train()
    optimizer.zero_grad()

    loss, metrics = compute_simpo_loss(
        model=model,
        chosen_ids=chosen_ids,
        chosen_targets=chosen_targets,
        rejected_ids=rejected_ids,
        rejected_targets=rejected_targets,
        beta=beta,
        gamma=gamma,
        sft_weight=sft_weight
    )

    loss.backward()
    if max_grad_norm > 0.0:
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        metrics["grad_norm"] = float(grad_norm)

    optimizer.step()
    return metrics


class SimPOTrainer:
    """
    Full Trainer class for Simple Preference Optimization (SimPO).
    
    Eliminates the reference model requirement of DPO and fixes length bias
    by using average token log-likelihood with target margin constraint.
    """
    def __init__(
        self,
        model: nn.Module,
        lr: float = 5e-5,
        beta: float = 2.0,
        gamma: float = 0.5,
        sft_weight: float = 0.0,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0
    ):
        self.model = model
        self.beta = beta
        self.gamma = gamma
        self.sft_weight = sft_weight
        self.max_grad_norm = max_grad_norm

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

    def train_step(
        self,
        chosen_ids: torch.Tensor,
        chosen_targets: torch.Tensor,
        rejected_ids: torch.Tensor,
        rejected_targets: torch.Tensor
    ) -> Dict[str, float]:
        return run_simpo_training_step(
            model=self.model,
            optimizer=self.optimizer,
            chosen_ids=chosen_ids,
            chosen_targets=chosen_targets,
            rejected_ids=rejected_ids,
            rejected_targets=rejected_targets,
            beta=self.beta,
            gamma=self.gamma,
            sft_weight=self.sft_weight,
            max_grad_norm=self.max_grad_norm
        )

    @torch.no_grad()
    def evaluate(
        self,
        chosen_ids: torch.Tensor,
        chosen_targets: torch.Tensor,
        rejected_ids: torch.Tensor,
        rejected_targets: torch.Tensor
    ) -> Dict[str, float]:
        self.model.eval()
        _, metrics = compute_simpo_loss(
            model=self.model,
            chosen_ids=chosen_ids,
            chosen_targets=chosen_targets,
            rejected_ids=rejected_ids,
            rejected_targets=rejected_targets,
            beta=self.beta,
            gamma=self.gamma,
            sft_weight=self.sft_weight
        )
        return metrics
