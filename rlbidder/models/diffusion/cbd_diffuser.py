"""CBD-Completer Diffusion Model.

This module implements the core CBD-Completer method: a diffusion model for
trajectory generation with inverse dynamics for action prediction.

CBD-Completer Training:
    1. Sample a random observed period length τ ∈ [1, H)
    2. Keep first τ timesteps clean, add noise to remaining H-τ timesteps
    3. Train UNet to predict clean trajectory (x0 prediction type)
    4. Jointly train IDM on the clean trajectories

CBD-Completer Inference:
    1. Condition on observed states (history up to current time)
    2. Use DDIM to generate the full trajectory
    3. Extract 4-state window around current time
    4. Use IDM to predict the action

Reference:
    CBD Paper: https://arxiv.org/pdf/2509.03348
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from rlbidder.models.diffusion.schedulers import create_ddpm_scheduler, create_ddim_scheduler
from rlbidder.models.diffusion.unet import ReturnsConditionedUNet1D
from rlbidder.models.diffusion.inverse_dynamics import InverseDynamicsModel


@dataclass
class CBDConfig:
    """Configuration for CBD-Completer model.

    Attributes:
        horizon: Sequence length (number of timesteps in trajectory).
        state_dim: Dimensionality of state observations.
        action_dim: Dimensionality of actions.
        embedding_dim: Hidden dimension for UNet.
        dim_mults: Channel multipliers for UNet levels.
        condition_dropout: Probability of dropping returns condition.
        num_train_timesteps: Number of diffusion steps for training.
        num_inference_steps: Number of DDIM steps for inference.
        idm_hidden_dim: Hidden dimension for inverse dynamics MLP.
        clip_sample: Whether to clip generated samples.
    """
    horizon: int = 48
    state_dim: int = 16
    action_dim: int = 1
    embedding_dim: int = 128
    dim_mults: tuple[int, ...] = (1, 2, 4)
    condition_dropout: float = 0.25
    num_train_timesteps: int = 10
    num_inference_steps: int = 5
    idm_hidden_dim: int = 256
    clip_sample: bool = True


class CBDDiffuser(nn.Module):
    """CBD-Completer Diffusion Model.

    Combines a returns-conditioned UNet for trajectory generation with an
    inverse dynamics model for action prediction. Uses HuggingFace Diffusers
    schedulers for noise management.

    Args:
        config: CBDConfig with model hyperparameters.
    """

    def __init__(self, config: CBDConfig) -> None:
        super().__init__()
        self.config = config

        # UNet for trajectory denoising
        self.unet = ReturnsConditionedUNet1D(
            horizon=config.horizon,
            transition_dim=config.state_dim,
            embedding_dim=config.embedding_dim,
            dim_mults=config.dim_mults,
            condition_dropout=config.condition_dropout,
        )

        # Inverse dynamics model
        self.idm = InverseDynamicsModel(
            state_dim=config.state_dim,
            action_dim=config.action_dim,
            hidden_dim=config.idm_hidden_dim,
        )

        # DDPM scheduler for training
        self.train_scheduler = create_ddpm_scheduler(
            num_train_timesteps=config.num_train_timesteps,
            clip_sample=config.clip_sample,
        )

        # DDIM scheduler for fast inference (created lazily)
        self._inference_scheduler = None

    @property
    def inference_scheduler(self):
        """Lazily create inference scheduler."""
        if self._inference_scheduler is None:
            self._inference_scheduler = create_ddim_scheduler(
                num_train_timesteps=self.config.num_train_timesteps,
                num_inference_steps=self.config.num_inference_steps,
                clip_sample=self.config.clip_sample,
            )
        return self._inference_scheduler

    def compute_loss(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute CBD-Completer training loss.

        Implements the CBD-Completer training procedure:
        1. Sample random observed period τ
        2. Add noise only to future states (positions τ to H)
        3. Predict clean trajectory
        4. Compute diffusion loss on future portion only
        5. Compute IDM loss on full trajectory

        Args:
            states: State trajectories of shape (B, H, state_dim).
            actions: Action sequences of shape (B, H, action_dim).
            returns: Normalized returns of shape (B, 1).
            mask: Valid timestep mask of shape (B, H).

        Returns:
            Tuple of (total_loss, info_dict) where info_dict contains
            individual loss components.
        """
        B, H, S = states.shape
        device = states.device

        # Sample random diffusion timesteps
        t = torch.randint(0, self.config.num_train_timesteps, (B,), device=device, dtype=torch.long)

        # Sample random observed period for CBD-Completer
        # τ ∈ [1, H) - at least 1 observed, at least 1 to predict
        observed_len = torch.randint(1, H, (1,), device=device).item()

        # Add noise to states
        noise = torch.randn_like(states)
        noisy_states = self.train_scheduler.add_noise(states, noise, t)

        # CBD-Completer: keep observed portion clean
        # Concatenate clean observed states with noisy future states
        conditioned_states = torch.cat([
            states[:, :observed_len, :],           # Clean observed
            noisy_states[:, observed_len:, :],     # Noisy future
        ], dim=1)

        # Predict clean trajectory
        pred_states = self.unet(conditioned_states, t, returns)

        # Diffusion loss: MSE on future portion only (where noise was added)
        # Since prediction_type="sample", we predict x0 directly
        future_pred = pred_states[:, observed_len:, :]
        future_target = states[:, observed_len:, :]
        future_mask = mask[:, observed_len:]

        if future_mask.sum() > 0:
            # Masked MSE loss
            diff = (future_pred - future_target) ** 2
            diff = diff * future_mask.unsqueeze(-1).float()
            diffusion_loss = diff.sum() / (future_mask.sum() * S + 1e-8)
        else:
            diffusion_loss = torch.tensor(0.0, device=device, requires_grad=True)

        # IDM loss on full trajectories
        idm_loss = self.idm.compute_loss(states, actions, mask)

        # Combined loss (equal weighting as in original)
        total_loss = 0.5 * (diffusion_loss + idm_loss)

        info = {
            "diffusion_loss": diffusion_loss.detach(),
            "idm_loss": idm_loss.detach(),
            "observed_len": observed_len,
        }

        return total_loss, info

    @torch.no_grad()
    def generate(
        self,
        observed_states: torch.Tensor,
        returns: torch.Tensor,
    ) -> torch.Tensor:
        """Generate trajectory conditioned on observed states.

        Uses DDIM for fast sampling. The observed states are kept fixed
        throughout the denoising process (inpainting-style conditioning).
        Per paper: no classifier-free guidance (ω=1, conditional only).

        Args:
            observed_states: Observed state history of shape (B, T_obs, state_dim).
            returns: Target returns of shape (B, 1).

        Returns:
            Generated trajectory of shape (B, H, state_dim).
        """
        B = observed_states.shape[0]
        T_obs = observed_states.shape[1]
        H = self.config.horizon
        S = self.config.state_dim
        device = observed_states.device

        # Initialize with noise (for unobserved portion)
        # Use deterministic seed for reproducibility (matching original)
        generator = torch.Generator(device=device).manual_seed(1019)
        x = 0.5 * torch.randn(B, H, S, device=device, generator=generator)

        # Apply initial conditioning: replace observed portion with clean states
        x = self._apply_conditioning(x, observed_states)

        # DDIM sampling loop
        scheduler = self.inference_scheduler
        scheduler.set_timesteps(self.config.num_inference_steps, device=device)

        for t in scheduler.timesteps:
            t_batch = t.expand(B)
            pred = self.unet(x, t_batch, returns, use_dropout=False, force_dropout=False)
            x = scheduler.step(pred, t, x).prev_sample
            x = self._apply_conditioning(x, observed_states)

        return x

    def _apply_conditioning(
        self,
        x: torch.Tensor,
        observed_states: torch.Tensor,
    ) -> torch.Tensor:
        """Apply inpainting-style conditioning.

        Replace the observed portion of x with the clean observed states.

        Args:
            x: Current trajectory of shape (B, H, state_dim).
            observed_states: Observed states of shape (B, T_obs, state_dim).

        Returns:
            Conditioned trajectory of shape (B, H, state_dim).
        """
        T_obs = observed_states.shape[1]
        x = x.clone()
        x[:, :T_obs, :] = observed_states
        return x

    @torch.no_grad()
    def predict_action(
        self,
        observed_states: torch.Tensor,
        returns: torch.Tensor,
        current_timestep: int,
    ) -> torch.Tensor:
        """End-to-end action prediction.

        1. Generate trajectory conditioned on observed states
        2. Extract 4-state window around current timestep
        3. Predict action via IDM

        Args:
            observed_states: Observed state history of shape (B, T_obs, state_dim).
            returns: Target returns of shape (B, 1).
            current_timestep: Current timestep index (0-indexed).

        Returns:
            Predicted action of shape (B, action_dim).
        """
        B = observed_states.shape[0]
        T_obs = observed_states.shape[1]
        H = self.config.horizon
        S = self.config.state_dim
        device = observed_states.device

        # Generate full trajectory
        trajectory = self.generate(observed_states, returns)

        # Current position in trajectory (0-indexed)
        t = current_timestep

        # Extract states for IDM: [s_{t-2}, s_{t-1}, s_t, s_{t+1}]
        # Handle boundary cases with zero padding
        s_t = observed_states[:, t:t+1, :] if t < T_obs else trajectory[:, t:t+1, :]

        # s_{t-1} and s_{t-2} from observed states (with zero padding for early timesteps)
        if t >= 1 and t - 1 < T_obs:
            s_t_1 = observed_states[:, t-1:t, :]
        elif t >= 1:
            s_t_1 = trajectory[:, t-1:t, :]
        else:
            s_t_1 = torch.zeros(B, 1, S, device=device)

        if t >= 2 and t - 2 < T_obs:
            s_t_2 = observed_states[:, t-2:t-1, :]
        elif t >= 2:
            s_t_2 = trajectory[:, t-2:t-1, :]
        else:
            s_t_2 = torch.zeros(B, 1, S, device=device)

        # s_{t+1} from generated trajectory
        if t + 1 < H:
            s_t_1_next = trajectory[:, t+1:t+2, :]
        else:
            s_t_1_next = torch.zeros(B, 1, S, device=device)

        # Concatenate state window: [s_{t-2}, s_{t-1}, s_t, s_{t+1}]
        state_window = torch.cat([s_t_2, s_t_1, s_t, s_t_1_next], dim=-1)  # (B, 1, 4*S)
        state_window = state_window.squeeze(1)  # (B, 4*S)

        # Predict action via IDM
        action = self.idm(state_window)

        return action
