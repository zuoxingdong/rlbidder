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


class InverseDynamicsModel(nn.Module):
    """MLP-based Inverse Dynamics Model.

    Predicts action from a 4-state window: [s_{t-2}, s_{t-1}, s_t, s_{t+1}] -> a_t

    The 4-state window provides context for the transition, enabling the model
    to better predict the action. This matches the original CBD paper design.

    Args:
        state_dim: Dimensionality of state observations.
        action_dim: Dimensionality of actions (typically 1 for bidding alpha).
        hidden_dim: Hidden layer dimension.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 1,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim

        # 4-state window input: [s_{t-2}, s_{t-1}, s_t, s_{t+1}]
        input_dim = 4 * state_dim

        # 4-layer MLP matching original implementation
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, action_dim),
        )

    def forward(self, state_window: torch.Tensor) -> torch.Tensor:
        """Predict action from state window.

        Args:
            state_window: Concatenated states of shape (B, 4*state_dim) or (B, 4, state_dim).

        Returns:
            Predicted action of shape (B, action_dim).
        """
        if state_window.ndim == 3:
            # (B, 4, state_dim) -> (B, 4*state_dim)
            state_window = state_window.reshape(state_window.shape[0], -1)

        return self.mlp(state_window)

    def compute_loss(
        self,
        trajectories: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute IDM loss on trajectory batch.

        For each valid timestep t, extract [s_{t-2}, s_{t-1}, s_t, s_{t+1}] and
        predict a_t. Mask out invalid positions (padding and boundary effects).

        Args:
            trajectories: State trajectories of shape (B, H, state_dim).
            actions: Action sequences of shape (B, H, action_dim).
            mask: Valid timestep mask of shape (B, H), True for valid positions.

        Returns:
            Scalar MSE loss over valid predictions.
        """
        B, H, S = trajectories.shape
        A = actions.shape[-1]
        device = trajectories.device

        # For IDM, we need positions t where we have [t-2, t-1, t, t+1]
        # Valid range: t in [2, H-2] (0-indexed), so we predict actions at positions 2 to H-2
        # But we also need actions at t, which means t in [0, H-2] for action indexing

        # Extract state windows for all valid positions
        # s_{t-2}: trajectories[:, :-3, :]  -> positions 0 to H-4 (for t=2 to H-1)
        # s_{t-1}: trajectories[:, 1:-2, :] -> positions 1 to H-3
        # s_t:     trajectories[:, 2:-1, :] -> positions 2 to H-2
        # s_{t+1}: trajectories[:, 3:, :]   -> positions 3 to H-1

        # We need at least 4 timesteps
        if H < 4:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # Handle boundary: pad with zeros for early timesteps
        # Simpler approach: construct windows with zero-padding for missing states
        states_padded = F.pad(trajectories, (0, 0, 2, 0), mode="constant", value=0)  # Pad 2 at start
        # Now states_padded has shape (B, H+2, S)
        # For position t in original, s_t is at states_padded[:, t+2, :]
        # s_{t-2} is at states_padded[:, t, :]
        # s_{t-1} is at states_padded[:, t+1, :]
        # s_{t+1} is at states_padded[:, t+3, :] if t+1 < H else zeros

        # For each position t in [0, H-2], we predict action a_t
        # We need s_{t+1} which exists for t in [0, H-2]
        valid_len = H - 1  # Can predict actions for positions 0 to H-2

        # Extract windows
        s_t_2 = states_padded[:, :valid_len, :]      # (B, H-1, S)
        s_t_1 = states_padded[:, 1:valid_len+1, :]   # (B, H-1, S)
        s_t = states_padded[:, 2:valid_len+2, :]     # (B, H-1, S)
        s_t_1_next = trajectories[:, 1:, :]          # (B, H-1, S) - s_{t+1}

        # Concatenate: [s_{t-2}, s_{t-1}, s_t, s_{t+1}]
        state_windows = torch.cat([s_t_2, s_t_1, s_t, s_t_1_next], dim=-1)  # (B, H-1, 4*S)
        state_windows = state_windows.reshape(-1, 4 * S)  # (B*(H-1), 4*S)

        # Target actions (positions 0 to H-2)
        target_actions = actions[:, :-1, :].reshape(-1, A)  # (B*(H-1), A)

        # Mask for valid positions
        valid_mask = mask[:, :-1].reshape(-1)  # (B*(H-1),)

        # Predict
        pred_actions = self.mlp(state_windows)  # (B*(H-1), A)

        # Masked MSE loss
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        loss = F.mse_loss(pred_actions[valid_mask], target_actions[valid_mask])
        return loss
