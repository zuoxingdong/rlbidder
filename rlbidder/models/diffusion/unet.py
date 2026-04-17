"""Returns-Conditioned UNet1D for CBD-Completer.

This module provides a wrapper around HuggingFace Diffusers' UNet1DModel that
adds returns conditioning for trajectory generation.

Key features:
    - Uses HF Diffusers UNet1DModel with DownResnetBlock1D/UpResnetBlock1D/MidResTemporalBlock1D
      blocks, which route temb through ResidualTemporalBlock1D and actually inject it
    - use_timestep_embedding=True produces temb of shape (B, temb_channels) as expected
    - Returns conditioning: raw concat [time_embed | returns_embed] (256-dim) injected
      at every ResidualTemporalBlock1D layer via per-block Linear(256, out_ch)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from diffusers import UNet1DModel
from diffusers.models.resnet import ResidualTemporalBlock1D


class ReturnsConditionedUNet1D(nn.Module):
    """UNet1D with returns conditioning properly injected at every ResNet block.

    Uses DownResnetBlock1D / UpResnetBlock1D / MidResTemporalBlock1D which all
    route the time embedding through ResidualTemporalBlock1D. That block projects
    temb to the channel dimension and adds it to the hidden states, so conditioning
    actually reaches the weights.

    The raw [time_embed | returns_embed] concat (2*embedding_dim) is passed as
    temb to each block. Each block learns its own Linear(256, out_ch) projection,
    matching the CBD author's per-block specialization design.

    Args:
        horizon: Sequence length (number of timesteps in trajectory).
        transition_dim: Dimensionality of state observations.
        embedding_dim: Hidden dimension for UNet and returns embedding.
        dim_mults: Channel multipliers for each UNet level.
    """

    def __init__(
        self,
        horizon: int,
        transition_dim: int,
        embedding_dim: int = 128,
        dim_mults: tuple[int, ...] = (1, 2, 4),
        condition_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.condition_dropout = condition_dropout

        self.transition_dim = transition_dim
        self.embedding_dim = embedding_dim

        block_out_channels = tuple(embedding_dim * m for m in dim_mults)
        # temb_channels = block_out_channels[0] (set by UNet1DModel for ResNet blocks)
        temb_channels = block_out_channels[0]  # = embedding_dim

        # Returns embedding MLP: scalar -> embedding_dim
        self.returns_mlp = nn.Sequential(
            nn.Linear(1, embedding_dim),
            nn.Mish(),
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.Mish(),
            nn.Linear(embedding_dim * 4, embedding_dim),
        )

        # DownResnetBlock1D / UpResnetBlock1D use ResidualTemporalBlock1D internally,
        # which actually injects temb via: proj(temb) -> (B, out_ch, 1) added to features.
        # use_timestep_embedding=True makes the UNet expose time_mlp that produces
        # (B, temb_channels) — the correct shape for ResNet blocks.
        #
        # out_channels=block_out_channels[0] (not transition_dim) keeps the UNet backbone
        # entirely in 128-channel space, sidestepping GroupNorm(8, transition_dim) failures
        # when transition_dim is not divisible by 8 (e.g. 17 % 8 != 0).
        # A custom conditioning-aware output stage then projects back to transition_dim.
        num_levels = len(dim_mults)
        self.unet = UNet1DModel(
            sample_size=horizon,
            in_channels=transition_dim,
            out_channels=block_out_channels[0],
            extra_in_channels=0,
            time_embedding_type="fourier",
            use_timestep_embedding=True,
            act_fn="mish",
            block_out_channels=block_out_channels,
            down_block_types=("DownResnetBlock1D",) * num_levels,
            up_block_types=("UpResnetBlock1D",) * num_levels,
            mid_block_type="MidResTemporalBlock1D",
            layers_per_block=2,
        )

        # Match CBD author: pass raw cat([time_embed, returns_embed]) (256-dim)
        # directly to every block. Each block learns its own Linear(256, out_ch),
        # avoiding a shared condition_proj bottleneck (256→128).
        # HF hardcodes temb_channels=block_out_channels[0]=128, so we monkey-patch
        # each ResidualTemporalBlock1D.time_emb after construction.
        cond_dim = temb_channels + embedding_dim  # 128 + 128 = 256
        for module in self.unet.modules():
            if isinstance(module, ResidualTemporalBlock1D):
                out_ch = module.time_emb.out_features
                module.time_emb = nn.Linear(cond_dim, out_ch)

        # Conditioning-aware output stage:
        # ResidualTemporalBlock1D stays in block_out_channels[0]-channel space so
        # GroupNorm(8, 128) is always valid; temb is injected here too so
        # returns conditioning reaches the final output stage.
        # A plain Conv1d then projects to transition_dim (no norm, no activation needed).
        self.out_resnet = ResidualTemporalBlock1D(
            inp_channels=block_out_channels[0],
            out_channels=block_out_channels[0],
            embed_dim=cond_dim,
        )
        self.out_proj = nn.Conv1d(block_out_channels[0], transition_dim, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        returns: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass with returns conditioning injected at every ResNet block.

        Args:
            x: Noisy trajectory of shape (B, H, D) where B=batch, H=horizon, D=state_dim.
            timestep: Diffusion timestep of shape (B,) or scalar.
            returns: Returns-to-go of shape (B, 1).

        Returns:
            Predicted clean trajectory of shape (B, H, D).
        """
        B, H, D = x.shape

        # (B, H, D) -> (B, D, H) for Conv1d
        x = x.permute(0, 2, 1)

        # FM timesteps must be a float32 tensor of shape (B,).
        # Scalar paths (Python int/float) are intentionally unsupported: the inherited
        # HF boilerplate used dtype=torch.long which silently truncates any float t to 0,
        # mapping every timestep to the t=0 (clean-data) Fourier embedding.
        if not torch.is_tensor(timestep):
            raise TypeError(
                f"timestep must be a float32 tensor of shape (B,), got {type(timestep)}. "
                "Use torch.full((B,), t_val, dtype=torch.float32, device=device)."
            )
        timesteps = timestep
        if timesteps.ndim == 0:
            timesteps = timesteps.unsqueeze(0).to(x.device)
        if timesteps.shape[0] != B:
            timesteps = timesteps.expand(B)
        if timesteps.device != x.device:
            timesteps = timesteps.to(x.device)

        # Time embedding: fourier projection -> MLP -> (B, temb_channels)
        # self.unet.time_proj: (B,) -> (B, fourier_dim)
        # self.unet.time_mlp:  (B, fourier_dim) -> (B, temb_channels)
        time_embed = self.unet.time_mlp(self.unet.time_proj(timesteps).to(x.dtype))

        returns_embed = self.returns_mlp(returns)  # (B, embedding_dim)

        # Returns conditioning dropout: zero out returns_embed for a fraction of
        # the batch during training. Prevents return-overfitting and forces the
        # UNet to learn trajectory dynamics independent of returns.
        if self.training and self.condition_dropout > 0:
            drop_mask = (torch.rand(B, device=returns_embed.device) > self.condition_dropout).float()
            returns_embed = returns_embed * drop_mask[:, None]

        # Raw concat: [time_embed | returns_embed] -> (B, 2*embedding_dim = 256)
        # Each block's time_emb_act(Mish) → time_emb(Linear(256, out_ch)) learns
        # its own projection, matching CBD author's per-block specialization.
        temb = torch.cat([time_embed, returns_embed], dim=-1)

        # Run UNet blocks with the combined temb.
        # DownResnetBlock1D / UpResnetBlock1D / MidResTemporalBlock1D all pass temb
        # through to ResidualTemporalBlock1D which injects it into the hidden states.
        down_block_res_samples = ()
        for block in self.unet.down_blocks:
            x, res_samples = block(hidden_states=x, temb=temb)
            down_block_res_samples += res_samples

        if self.unet.mid_block is not None:
            x = self.unet.mid_block(x, temb)

        for block in self.unet.up_blocks:
            res_samples = down_block_res_samples[-1:]
            down_block_res_samples = down_block_res_samples[:-1]
            x = block(x, res_hidden_states_tuple=res_samples, temb=temb)

        # Conditioning-aware output stage: temb reaches here too
        x = self.out_resnet(x, temb)
        x = self.out_proj(x)

        # (B, D, H) -> (B, H, D)
        x = x.permute(0, 2, 1)
        return x
