"""Inverse Dynamics Model for CBD-Completer.

The Inverse Dynamics Model (IDM) predicts actions from state transitions.
Given a window of consecutive states [s_{t-2}, s_{t-1}, s_t, s_{t+1}], it
predicts the action a_t that caused the transition from s_t to s_{t+1}.

This is a key component of CBD: the diffusion model generates state trajectories,
and the IDM converts them to actions for execution.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlbidder.models.distributions import BiasedSoftplusNormal
from rlbidder.models.networks import NormalHead
from rlbidder.models.transformers import GatedMLP


class _SwiGLUBlock(nn.Module):
    """Pre-norm SwiGLU residual block: x = x + GatedMLP(RMSNorm(x))."""

    def __init__(self, hidden_dim: int, intermediate_size: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(hidden_dim)
        self.mlp  = GatedMLP(hidden_dim, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.norm(x))


class InverseDynamicsModel(nn.Module):
    """Stochastic IDM with pre-norm SwiGLU backbone.

    Predicts a Gaussian action distribution from a 4-state window:
    [s_{t-2}, s_{t-1}, s_t, s_{t+1}] -> (mean, std) of a_t.

    The MLP body uses stacked pre-norm SwiGLU blocks (GatedMLP + nn.RMSNorm)
    following the Qwen3/LLaMA3 FFN pattern:
        x = x + GatedMLP(RMSNorm(x))

    Args:
        state_dim: Dimensionality of state observations.
        action_dim: Dimensionality of actions (typically 1 for bidding alpha).
        hidden_dim: Model width for all SwiGLU blocks.
        num_blocks: Number of pre-norm SwiGLU residual blocks.
        intermediate_size: GatedMLP intermediate dimension. Defaults to
            ceil(8/3 * hidden_dim) rounded up to multiple of 256.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 1,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        intermediate_size: int | None = None,
        std_softplus_bias: float = 1.38,
    ) -> None:
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim

        # 4-state window input: [s_{t-2}, s_{t-1}, s_t, s_{t+1}]
        input_dim = 4 * state_dim

        # Default: 8/3 expansion aligned to 256 (Qwen3/LLaMA3 standard)
        if intermediate_size is None:
            intermediate_size = int(8 / 3 * hidden_dim)
            intermediate_size = ((intermediate_size + 255) // 256) * 256

        # Input projection: flat window -> model dimension (no bias; norms handle centering)
        self.input_proj = nn.Linear(input_dim, hidden_dim, bias=False)

        # Pre-norm SwiGLU blocks: x = x + GatedMLP(RMSNorm(x))
        self.blocks = nn.ModuleList([_SwiGLUBlock(hidden_dim, intermediate_size) for _ in range(num_blocks)])

        # Final norm before action head
        self.output_norm = nn.RMSNorm(hidden_dim)

        # Stochastic head: outputs (mean, std) for a Gaussian distribution.
        # biased_softplus with no upper clip (TorchRL convention): gradients flow
        # at any std magnitude; alpha/temperature drives entropy to target naturally.
        # std_softplus_bias matches the scaled action std (~1.38 from scale_transitions.py),
        # giving the correct prior width before the alpha tuner drives toward target_entropy.
        self.action_head = NormalHead(
            in_features=hidden_dim,
            out_features=action_dim,
            std_softplus_bias=std_softplus_bias,
            std_softplus_min=1e-2,
        )

    def forward(self, state_window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict action distribution from state window.

        Args:
            state_window: Concatenated states of shape (B, 4*state_dim) or (B, 4, state_dim).

        Returns:
            Tuple of (mean, std), each of shape (B, action_dim).
        """
        if state_window.ndim == 3:
            state_window = state_window.reshape(state_window.shape[0], -1)
        x = self.input_proj(state_window)
        for block in self.blocks:
            x = block(x)
        return self.action_head(self.output_norm(x))

    def compute_loss(
        self,
        trajectories: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute stochastic IDM loss on trajectory batch.

        For each valid timestep t, extract [s_{t-2}, s_{t-1}, s_t, s_{t+1}] and
        predict the action distribution for a_t. Returns NLL loss and entropy
        for SAC-style entropy regularization in the caller.

        Args:
            trajectories: State trajectories of shape (B, H, state_dim).
            actions: Action sequences of shape (B, H, action_dim).
            mask: Valid timestep mask of shape (B, H), True for valid positions.

        Returns:
            Tuple of (nll_loss, entropy), both scalar tensors.
            nll_loss: Negative log-likelihood of true actions under predicted distribution.
            entropy: MC entropy estimate (-log_prob of a fresh sample).
        """
        B, H, S = trajectories.shape
        A = actions.shape[-1]
        device = trajectories.device

        if H < 4:
            zero = torch.tensor(0.0, device=device, requires_grad=True)
            return zero, zero, zero

        # Pad 2 zeros at the start to handle boundary cases (t=0, t=1)
        states_padded = F.pad(trajectories, (0, 0, 2, 0), mode="constant", value=0)  # (B, H+2, S)

        # For each position t in [0, H-2], predict action a_t from window
        valid_len = H - 1

        s_t_2 = states_padded[:, :valid_len, :]       # (B, H-1, S)
        s_t_1 = states_padded[:, 1:valid_len+1, :]    # (B, H-1, S)
        s_t = states_padded[:, 2:valid_len+2, :]      # (B, H-1, S)
        s_t_1_next = trajectories[:, 1:, :]           # (B, H-1, S)

        # Concatenate: [s_{t-2}, s_{t-1}, s_t, s_{t+1}]
        state_windows = torch.cat([s_t_2, s_t_1, s_t, s_t_1_next], dim=-1)  # (B, H-1, 4*S)
        state_windows = state_windows.reshape(-1, 4 * S)                      # (B*(H-1), 4*S)

        # Target actions (positions 0 to H-2)
        target_actions = actions[:, :-1, :].reshape(-1, A)  # (B*(H-1), A)

        # Mask for valid positions
        valid_mask = mask[:, :-1].reshape(-1)  # (B*(H-1),)

        if valid_mask.sum() == 0:
            zero = torch.tensor(0.0, device=device, requires_grad=True)
            return zero, zero, zero

        # Forward pass: get (mean, std) for all positions, then filter to valid
        mean, std = self(state_windows)  # (B*(H-1), A) each

        mean_v = mean[valid_mask]   # (N_valid, A)
        std_v = std[valid_mask]     # (N_valid, A)
        target_v = target_actions[valid_mask]

        dist = BiasedSoftplusNormal(loc=mean_v, scale=std_v, safe_bound_eps=1e-6)

        # NLL loss (behavioral cloning)
        nll_loss = -dist.log_prob(target_v).mean()

        # MC entropy estimate for SAC-style regularization:
        #   entropy ≈ -E[log π(a)] where a ~ π
        sampled = dist.rsample()
        entropy = -dist.log_prob(sampled).mean()

        # Mean predicted std — useful for monitoring distribution sharpness
        mean_std = std_v.mean()

        return nll_loss, entropy, mean_std
