"""Flow Matching Scheduler for FM-CBD.

Implements the linear-interpolation / Euler-ODE variant of Flow Matching
(Lipman et al. 2023, Liu et al. 2023 / Rectified Flow convention).

Convention (matches FLOW_MATCHING_CBD.md Section 2.6):
    - t=0  →  clean data  x_0
    - t=1  →  pure noise  epsilon ~ N(0, I)
    - Forward (training): x_t = (1-t) * x_0 + t * epsilon
    - Velocity target:    v*  = epsilon - x_0   (constant along the path)
    - Inference:          x_{t-dt} = x_t - dt * v_theta(x_t, t)
                          stepping from t=1 down to t=0

This class does NOT subclass nn.Module — it carries no learnable parameters.
"""

from __future__ import annotations

import torch


class FlowMatchingScheduler:
    """Minimal pure-PyTorch scheduler for Flow Matching.

    Replaces DDPMScheduler (training) + DDIMScheduler (inference) with
    closed-form linear interpolation and a fixed-step Euler ODE.

    Args:
        num_inference_steps: Number of Euler steps from t=1 to t=0.
            5-10 steps are typically sufficient for CBD trajectories.
    """

    def __init__(
        self,
        num_inference_steps: int = 10,
        beta_alpha: float = 1.5,
    ) -> None:
        self.num_inference_steps = num_inference_steps
        self.beta_alpha = beta_alpha

    # ------------------------------------------------------------------
    # Training helpers
    # ------------------------------------------------------------------

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample continuous t ~ Beta(1.5, 1.0) for training, clamped to (0.001, 1.0).

        Beta(1.5, 1.0) has PDF ∝ sqrt(t), a monotonically increasing ramp that
        over-samples the high-noise regime (t near 1) where the velocity field is
        hardest to learn. This is inspired by pi0.

        The [0.001, 1.0) clamping avoids:
          - t=0: degenerate zero-noise input, near-zero gradient signal.
          - t=1: pure-noise input where Beta density peaks; adds numerical stability.

        Args:
            batch_size: Number of samples in the batch.
            device: Target device.

        Returns:
            Float32 tensor of shape (B,) with values in [0.001, 1.0).
        """
        t = torch.distributions.Beta(
            torch.tensor(self.beta_alpha, device=device),
            torch.tensor(1.0, device=device),
        ).sample((batch_size,))
        return t * 0.999 + 0.001

    def interpolate(
        self,
        x_0: torch.Tensor,
        epsilon: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Linear interpolation: x_t = (1-t) * x_0 + t * epsilon.

        Args:
            x_0:     Clean data of shape (B, H, S).
            epsilon: Gaussian noise of shape (B, H, S).
            t:       Continuous time in [0, 1] of shape (B,).

        Returns:
            Interpolated x_t of shape (B, H, S).
        """
        t_bcast = t[:, None, None]  # (B, 1, 1) — broadcasts over H and S
        return (1.0 - t_bcast) * x_0 + t_bcast * epsilon

    def velocity_target(
        self,
        x_0: torch.Tensor,
        epsilon: torch.Tensor,
    ) -> torch.Tensor:
        """Constant velocity target: v* = epsilon - x_0.

        The target is the same for all t along the linear path.

        Args:
            x_0:     Clean data of shape (B, H, S).
            epsilon: Gaussian noise of shape (B, H, S).

        Returns:
            Target velocity of shape (B, H, S).
        """
        return epsilon - x_0

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    @property
    def timesteps(self) -> list[float]:
        """Inference timesteps descending from 1.0 to dt.

        Returns a list of length ``num_inference_steps`` starting at t=1.0
        and ending at t=dt (i.e. one step before reaching t=0).
        """
        dt = 1.0 / self.num_inference_steps
        return [1.0 - i * dt for i in range(self.num_inference_steps)]

    def step_size(self) -> float:
        """Constant Euler step size: dt = 1 / num_inference_steps."""
        return 1.0 / self.num_inference_steps

    def euler_step(
        self,
        x_t: torch.Tensor,
        velocity: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """Single Euler reverse step: x_{t-dt} = x_t - dt * velocity.

        Args:
            x_t:      Current state at time t of shape (B, H, S).
            velocity: Predicted velocity v_theta(x_t, t) of shape (B, H, S).
            dt:       Step size (positive scalar = 1 / num_inference_steps).

        Returns:
            Next state at time t-dt of shape (B, H, S).
        """
        return x_t - dt * velocity
