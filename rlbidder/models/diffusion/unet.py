"""Returns-Conditioned UNet1D for CBD-Completer.

This module provides a wrapper around HuggingFace Diffusers' UNet1DModel that
adds returns conditioning for trajectory generation.

Key features:
    - Uses HF Diffusers UNet1DModel as the backbone
    - Returns conditioning via CONDITION PATH: [time_embed | returns_embed] injected
      at every block (additive modulation), matching original TemporalUnet design
    - Classifier-free guidance dropout during training
"""

from __future__ import annotations

import torch
import torch.nn as nn
from diffusers import UNet1DModel


class ReturnsConditionedUNet1D(nn.Module):
    """UNet1D with returns conditioning via condition path.

    Augments the time embedding with returns and passes the combined embedding
    to every block (additive modulation at each layer). This matches the
    original TemporalUnet design and aligns better with CBD-Completer's global
    returns-to-go conditioning.

    Args:
        horizon: Sequence length (number of timesteps in trajectory).
        transition_dim: Dimensionality of state observations.
        embedding_dim: Hidden dimension for UNet and returns embedding.
        dim_mults: Channel multipliers for each UNet level.
        condition_dropout: Probability of dropping returns condition during training.
    """

    def __init__(
        self,
        horizon: int,
        transition_dim: int,
        embedding_dim: int = 128,
        dim_mults: tuple[int, ...] = (1, 2, 4),
        condition_dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.transition_dim = transition_dim
        self.embedding_dim = embedding_dim
        self.condition_dropout = condition_dropout

        block_out_channels = tuple(embedding_dim * m for m in dim_mults)
        # HF fourier: time_embed_dim = block_out_channels[0] * 2
        time_embed_dim = block_out_channels[0] * 2
        returns_embed_dim = embedding_dim

        # Returns embedding MLP: scalar -> embedding_dim
        self.returns_mlp = nn.Sequential(
            nn.Linear(1, embedding_dim),
            nn.Mish(),
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.Mish(),
            nn.Linear(embedding_dim * 4, embedding_dim),
        )

        # Project [time_embed | returns_embed] back to time_embed_dim for block compatibility
        self.condition_proj = nn.Sequential(
            nn.Mish(),
            nn.Linear(time_embed_dim + returns_embed_dim, time_embed_dim),
        )

        # HF UNet1DModel: in_channels = transition_dim only (no returns as extra channels)
        self.unet = UNet1DModel(
            sample_size=horizon,
            in_channels=transition_dim,
            out_channels=transition_dim,
            extra_in_channels=0,
            time_embedding_type="fourier",
            block_out_channels=block_out_channels,
            down_block_types=("DownBlock1D", "DownBlock1D", "AttnDownBlock1D"),
            up_block_types=("AttnUpBlock1D", "UpBlock1D", "UpBlock1D"),
            act_fn="mish",
            norm_num_groups=8,
            layers_per_block=2,
        )

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        returns: torch.Tensor,
        use_dropout: bool = True,
        force_dropout: bool = False,
    ) -> torch.Tensor:
        """Forward pass with returns conditioning via condition path.

        Args:
            x: Noisy trajectory of shape (B, H, D) where B=batch, H=horizon, D=state_dim.
            timestep: Diffusion timestep of shape (B,) or scalar.
            returns: Returns-to-go of shape (B, 1).
            use_dropout: Whether to apply condition dropout (training only).
            force_dropout: Force dropout to zero (for CFG unconditional pass).

        Returns:
            Predicted clean trajectory of shape (B, H, D).
        """
        B, H, D = x.shape

        # Convert (B, H, D) -> (B, D, H) for Conv1d
        x = x.permute(0, 2, 1)

        # Timestep handling (match HF UNet1D)
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=x.device)
        elif timesteps.ndim == 0:
            timesteps = timesteps.unsqueeze(0).to(x.device)
        if timesteps.shape[0] != B:
            timesteps = timesteps.expand(B)
        if timesteps.device != x.device:
            timesteps = timesteps.to(x.device)

        # Time embedding from HF time_proj
        timestep_embed = self.unet.time_proj(timesteps)

        # Returns embedding with dropout
        returns_embed = self.returns_mlp(returns)
        if use_dropout and self.training:
            num_drop = int(B * self.condition_dropout)
            if num_drop > 0:
                drop_idx = torch.randperm(B, device=x.device)[:num_drop]
                mask = torch.ones(B, self.embedding_dim, device=x.device)
                mask[drop_idx] = 0
                returns_embed = returns_embed * mask
        if force_dropout:
            returns_embed = torch.zeros_like(returns_embed)

        # Condition path: concat [time | returns] -> project to time_embed_dim
        combined = torch.cat([timestep_embed, returns_embed], dim=-1)
        timestep_embed = self.condition_proj(combined)

        # Expand to spatial (B, time_embed_dim, H) for blocks
        timestep_embed = timestep_embed[..., None].repeat(1, 1, H).to(x.dtype)
        timestep_embed = timestep_embed.broadcast_to((B,) + timestep_embed.shape[1:])

        # Run UNet blocks manually with augmented conditioning
        down_block_res_samples = ()
        for block in self.unet.down_blocks:
            x, res_samples = block(hidden_states=x, temb=timestep_embed)
            down_block_res_samples += res_samples

        if self.unet.mid_block is not None:
            x = self.unet.mid_block(x, timestep_embed)

        for i, block in enumerate(self.unet.up_blocks):
            res_samples = down_block_res_samples[-1:]
            down_block_res_samples = down_block_res_samples[:-1]
            x = block(x, res_hidden_states_tuple=res_samples, temb=timestep_embed)

        if self.unet.out_block is not None:
            x = self.unet.out_block(x, timestep_embed)

        # Convert back (B, D, H) -> (B, H, D)
        x = x.permute(0, 2, 1)
        return x
