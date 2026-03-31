"""CBD-Completer Diffusion Model.

This module implements the core CBD-Completer method: a Flow Matching model for
trajectory generation with inverse dynamics for action prediction.

CBD-Completer Training:
    1. Sample a random observed period length τ ∈ [1, H)
    2. Keep first τ timesteps clean, interpolate remaining H-τ timesteps with FM
    3. Train UNet to predict velocity (v = ε − x₀) via Flow Matching
    4. Jointly train IDM on the clean trajectories

CBD-Completer Inference:
    1. Condition on observed states (history up to current time)
    2. Use Flow Matching (Euler ODE) to generate the full trajectory
    3. Extract 4-state window around current time
    4. Use IDM to predict the action

Reference:
    CBD Paper: https://arxiv.org/pdf/2509.03348
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from rlbidder.models.diffusion.flow_matching import FlowMatchingScheduler
from rlbidder.models.diffusion.unet import ReturnsConditionedUNet1D
from rlbidder.models.diffusion.inverse_dynamics import InverseDynamicsModel
from rlbidder.models.distributions import BiasedSoftplusNormal
from rlbidder.models.networks import LearnableScalar, init_trunc_normal


@dataclass
class CBDConfig:
    """Configuration for CBD-Completer model.

    Attributes:
        horizon: Sequence length (number of timesteps in trajectory).
        state_dim: Dimensionality of state observations.
        action_dim: Dimensionality of actions.
        embedding_dim: Hidden dimension for UNet.
        dim_mults: Channel multipliers for UNet levels.
        num_inference_steps: Number of Euler steps for FM inference.
        idm_hidden_dim: Hidden dimension for inverse dynamics MLP.
        aligner_lambda: Gradient step size for the Aligner (Eq. 14).
            Applied as: trajectory -= lambda * grad. Default 0.1 matches
            original code. Paper Table 5 shows robust across [0.001, 5.0].
    """
    horizon: int = 48
    state_dim: int = 16
    action_dim: int = 1
    embedding_dim: int = 128
    dim_mults: tuple[int, ...] = (1, 2, 4)
    num_inference_steps: int = 10
    idm_hidden_dim: int = 256
    idm_std_softplus_bias: float = 1.38
    aligner_lambda: float = 0.1
    target_entropy: float = -0.5
    alpha_init_value: float = 0.1
    idm_bc_alpha: float = 2.0  # NLL weight; increase to suppress entropy influence


class CBDDiffuser(nn.Module):
    """CBD-Completer Diffusion Model.

    Combines a returns-conditioned UNet for trajectory generation with an
    inverse dynamics model for action prediction. Uses Flow Matching for
    training and Euler ODE for inference.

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
        )

        # Inverse dynamics model
        self.idm = InverseDynamicsModel(
            state_dim=config.state_dim,
            action_dim=config.action_dim,
            hidden_dim=config.idm_hidden_dim,
            std_softplus_bias=config.idm_std_softplus_bias,
        )

        # Flow Matching scheduler for training and inference
        self.fm_scheduler = FlowMatchingScheduler(
            num_inference_steps=config.num_inference_steps,
        )

        # Learnable entropy temperature for IDM (SAC-style, matching DT)
        self.idm_alpha = LearnableScalar(
            init_value=math.log(config.alpha_init_value),
            log_space=True,
            min_log_value=math.log(1e-6),
            max_log_value=math.log(1e9),
        )

        # Aligner (optional): trajectory-level return model for gradient refinement.
        # Set via set_aligner() after loading a separately trained return model.
        self.aligner: nn.Module | None = None

        # Initialize custom conditioning modules only.
        # HF UNet backbone (including out_resnet/out_proj which are ResidualTemporalBlock1D
        # + Conv1d) keeps PyTorch-default Kaiming uniform, consistent with all other
        # ResNet blocks inside the backbone.
        for module in [self.unet.returns_mlp, self.unet.condition_proj, self.idm]:
            module.apply(lambda m: init_trunc_normal(m, std=0.02))

    def set_aligner(self, return_model: nn.Module) -> None:
        """Attach a trained trajectory return model as the Aligner.

        Once set, `predict_action()` will apply a single gradient refinement
        step (Eq. 14) to the generated trajectory before extracting actions.

        Args:
            return_model: Trained TrajectoryReturnModel (or compatible nn.Module
                that maps (B, H, state_dim) → (B, 1)).
        """
        self.aligner = return_model
        self.aligner.eval()
        for p in self.aligner.parameters():
            p.requires_grad_(False)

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
        2. FM-interpolate future states (positions τ to H)
        3. Predict velocity (v = ε − x₀)
        4. Compute FM loss on future portion only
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

        # Sample per-trajectory observed period for CBD-Completer
        # τ_i ∈ [1, traj_len_i) — clamp to actual trajectory length so τ
        # never falls into padded zero-state positions
        traj_lens = mask.sum(dim=1).long()  # (B,) actual lengths
        max_tau = traj_lens.clamp(min=2)    # need at least 1 observed + 1 future
        # Beta(1.0, 1.5): PDF ∝ (1-u)^0.5 — denser near u=0, biasing toward short
        # observed horizons (small τ). This over-samples the hard early-campaign
        # conditioning (τ=1 ≡ tick-0 at inference) which uniform sampling sees only
        # 1/(max_tau-1) ≈ 2% of the time despite being the guaranteed inference start.
        u = torch.distributions.Beta(
            torch.tensor(1.0, device=device),
            torch.tensor(1.5, device=device),
        ).sample((B,))                                                               # (B,) in [0, 1)
        observed_lens = (u * (max_tau - 1)).long() + 1                              # (B,) in [1, max_tau)

        noise = torch.randn_like(states)

        # FM: continuous t ~ U[0, 1], linear interpolation, velocity prediction
        t = self.fm_scheduler.sample_timesteps(B, device)           # (B,) float32
        noisy_states = self.fm_scheduler.interpolate(states, noise, t)
        target = self.fm_scheduler.velocity_target(states, noise)   # v* = eps - x_0

        # CBD-Completer: keep observed portion clean, noise/interpolation on future
        # Use masking instead of slicing to support per-sample τ
        pos = torch.arange(H, device=device).unsqueeze(0)          # (1, H)
        future_mask_tau = pos >= observed_lens.unsqueeze(1)         # (B, H)
        conditioned_states = torch.where(
            future_mask_tau.unsqueeze(-1),  # (B, H, 1)
            noisy_states,
            states,
        )

        pred = self.unet(conditioned_states, t, returns)

        # Loss on future portion only (where noise was added / interpolation applied)
        loss_mask = future_mask_tau & mask  # (B, H)

        if loss_mask.sum() > 0:
            diff = (pred - target) ** 2
            diff = diff * loss_mask.unsqueeze(-1).float()
            diffusion_loss = diff.sum() / (loss_mask.sum() * S + 1e-8)
        else:
            diffusion_loss = torch.tensor(0.0, device=device, requires_grad=True)

        # IDM loss: NLL + SAC-style entropy regularization (matching DT recipe)
        idm_nll_loss, idm_entropy, idm_std = self.idm.compute_loss(states, actions, mask)
        alpha, _ = self.idm_alpha(return_log=True)
        idm_actor_loss = self.config.idm_bc_alpha * idm_nll_loss - alpha.detach() * idm_entropy
        idm_alpha_loss = alpha * (idm_entropy.detach() - self.config.target_entropy)
        idm_total_loss = idm_actor_loss + idm_alpha_loss

        # Combined loss (equal weighting as in original)
        total_loss = 0.5 * (diffusion_loss + idm_total_loss)

        info = {
            "diffusion_loss": diffusion_loss.detach(),
            "idm_nll_loss": idm_nll_loss.detach(),
            "idm_entropy": idm_entropy.detach(),
            "idm_alpha": alpha.detach(),
            "idm_std": idm_std.detach(),
            "observed_len": observed_lens.float().mean().item(),
        }

        return total_loss, info

    @torch.no_grad()
    def generate(
        self,
        observed_states: torch.Tensor,
        returns: torch.Tensor,
    ) -> torch.Tensor:
        """Generate trajectory conditioned on observed states using Flow Matching.

        Runs a Euler ODE from t=1 (noise) to t=0 (data). The observed states are
        kept fixed at each step (inpainting-style conditioning).

        Args:
            observed_states: Observed state history of shape (B, T_obs, state_dim).
            returns: Target returns of shape (B, 1).

        Returns:
            Generated trajectory of shape (B, H, state_dim).
        """
        B = observed_states.shape[0]
        H = self.config.horizon
        S = self.config.state_dim
        device = observed_states.device

        # Initialize from standard Gaussian noise (t=1 in FM)
        x = torch.randn(B, H, S, device=device)

        # Apply initial conditioning: replace observed portion with clean states
        x = self._apply_conditioning(x, observed_states)

        # Euler ODE from t=1 (noise) to t=0 (data)
        dt = self.fm_scheduler.step_size()
        for t_val in self.fm_scheduler.timesteps:
            t_batch = torch.full((B,), t_val, dtype=torch.float32, device=device)
            velocity = self.unet(x, t_batch, returns)
            x = self.fm_scheduler.euler_step(x, velocity, dt)
            x = self._apply_conditioning(x, observed_states)
        # Clamp to valid range only after all steps (never mid-loop)
        x = x.clamp(-1.0, 1.0)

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

    def predict_action(
        self,
        observed_states: torch.Tensor,
        returns: torch.Tensor,
        current_timestep: int,
    ) -> torch.Tensor:
        """End-to-end action prediction.

        1. Generate trajectory conditioned on observed states (no_grad)
        2. (Optional) Aligner: refine trajectory via gradient step (Eq. 14)
        3. Extract 4-state window around current timestep
        4. Predict action via IDM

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

        # Generate full trajectory (no_grad via generate())
        with torch.no_grad():
            trajectory = self.generate(observed_states, returns)

        # Aligner: gradient ascent on predicted return — maximize rather than match a target.
        # The return model embeds CPA penalties, so maximizing it jointly improves conversions
        # and CPA compliance without needing an explicit target value.
        # Operates on the final clean trajectory (not per-step), so the return model sees
        # in-distribution trajectories — no OOD issue.
        if self.aligner is not None:
            trajectory = trajectory.detach().requires_grad_(True)
            pred_return = self.aligner(trajectory)
            grad = torch.autograd.grad(pred_return.sum(), trajectory)[0]
            trajectory = (trajectory + self.config.aligner_lambda * grad).detach()
            trajectory = self._apply_conditioning(trajectory, observed_states)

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

        # Predict action via IDM: use deterministic_sample (mean) at inference,
        # matching DT's inference behaviour with a stochastic Gaussian head.
        mean, std = self.idm(state_window)
        dist = BiasedSoftplusNormal(loc=mean, scale=std, safe_bound_eps=1e-6)
        action = dist.deterministic_sample

        return action
