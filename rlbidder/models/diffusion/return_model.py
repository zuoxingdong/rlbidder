"""Trajectory Return Model (Aligner) for CBD.

Two architectures available:
1. ``TrajectoryReturnModel`` — Conv-based HalfJannerUNet (matches original paper)
2. ``TransformerReturnModel`` — Causal transformer with RoPE + last-token linear probe

Both map a full trajectory (B, H, state_dim) → scalar return prediction (B, 1).

Conv-based (HalfJannerUNet) matching the original CBD code's
``traj_return_model.py:HalfJannerUNet1d`` architecture exactly:

- Down blocks: HF Diffusers' ``DownResnetBlock1D`` with cumulative-product
  channel multipliers (dim_mults=(1,2,2,2) → channels 128,256,512,1024)
- Mid block: single ``ResidualTemporalBlock1D`` + ``Downsample1D``
  (original's ``mid_block2`` is commented out)
- Head: flatten + concat time_emb → Linear → Mish → Linear → scalar

Maps a full trajectory (B, H, state_dim) → scalar return prediction (B, 1).
Used at inference to refine generated trajectories via a single gradient step
on the final clean output (Paper Eq. 14).

Reference:
    CBD Paper Section 3.2, Eq. 12-14
    Original code: traj_return_model.py (HalfJannerUNet1d)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from diffusers.models.unets.unet_1d_blocks import DownResnetBlock1D, Downsample1D
from diffusers.models.resnet import ResidualTemporalBlock1D


class PositionalEmbedding(nn.Module):
    """Sinusoidal positional embedding for timestep conditioning."""

    def __init__(self, dim: int, max_positions: int = 10000) -> None:
        super().__init__()
        self.dim = dim
        self.max_positions = max_positions

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        freqs = torch.arange(0, self.dim // 2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.dim // 2 - 1)
        freqs = (1 / self.max_positions) ** freqs
        x = x.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([x.cos(), x.sin()], dim=-1)


@dataclass
class ReturnModelConfig:
    """Configuration for TrajectoryReturnModel.

    Attributes:
        horizon: Trajectory length (number of timesteps).
        state_dim: Dimensionality of state observations.
        model_dim: Base channel dimension for conv blocks.
        emb_dim: Timestep embedding dimension.
        dim_mults: Channel multipliers (applied via cumulative product,
            matching the original code's ``np.cumprod(dim_mult)``).
        kernel_size: Conv1d kernel size for ResNet blocks.
    """
    horizon: int = 48
    state_dim: int = 16
    model_dim: int = 128
    emb_dim: int = 128
    dim_mults: tuple[int, ...] = (1, 2, 2, 2)
    kernel_size: int = 3


class TrajectoryReturnModel(nn.Module):
    """Trajectory-level return predictor for CBD Aligner.

    Exactly matches the original HalfJannerUNet1d architecture:
    - Down blocks with cumulative-product channel scaling
    - Single mid block (ResBlock + Downsample), NOT the full ValueFunctionMidBlock1D
    - Time embedding projected to model_dim, concatenated with flattened features
    - Linear → Mish → Linear head

    Training: MSE regression on (trajectory, return) pairs (Eq. 12).
    Inference: Provides gradient for trajectory refinement (Eq. 14).

    Args:
        config: ReturnModelConfig with model hyperparameters.
    """

    def __init__(self, config: ReturnModelConfig) -> None:
        super().__init__()
        self.config = config

        # Channel dimensions: original uses np.cumprod(dim_mults)
        # (1,2,2,2) → cumprod → (1,2,4,8) → channels (128,256,512,1024)
        cumprod_mults = np.cumprod(config.dim_mults).tolist()
        dims = [config.state_dim] + [config.model_dim * m for m in cumprod_mults]
        in_out = list(zip(dims[:-1], dims[1:]))
        num_levels = len(in_out)

        # Timestep embedding: positional → MLP → model_dim
        self.map_noise = PositionalEmbedding(config.emb_dim)
        self.map_emb = nn.Sequential(
            nn.Linear(config.emb_dim, config.model_dim * 4),
            nn.Mish(),
            nn.Linear(config.model_dim * 4, config.model_dim),
        )

        # Down blocks using HF Diffusers' DownResnetBlock1D
        # Each block: 2 ResidualTemporalBlock1D + optional Downsample
        self.downs = nn.ModuleList()
        horizon = config.horizon
        for i, (dim_in, dim_out) in enumerate(in_out):
            is_last = i >= num_levels - 1
            self.downs.append(
                DownResnetBlock1D(
                    in_channels=dim_in,
                    out_channels=dim_out,
                    num_layers=2,
                    temb_channels=config.model_dim,
                    add_downsample=not is_last,
                )
            )
            if not is_last:
                horizon = horizon // 2

        # Mid block: single ResBlock(mid_dim → mid_dim//2) + Downsample
        # Original's mid_block2 is commented out — only one mid block
        mid_dim = dims[-1]
        mid_dim_2 = mid_dim // 2
        self.mid_res = ResidualTemporalBlock1D(
            inp_channels=mid_dim,
            out_channels=mid_dim_2,
            embed_dim=config.model_dim,
            kernel_size=5,
        )
        self.mid_down = Downsample1D(mid_dim_2, use_conv=True)
        horizon = horizon // 2

        # Head: [flattened_features | time_embedding] → scalar
        fc_dim = mid_dim_2 * max(horizon, 1)
        self.head = nn.Sequential(
            nn.Linear(fc_dim + config.model_dim, fc_dim // 2),
            nn.Mish(),
            nn.Linear(fc_dim // 2, 1),
        )

    def forward(self, trajectory: torch.Tensor) -> torch.Tensor:
        """Predict scalar return from a state trajectory.

        Args:
            trajectory: State trajectory of shape (B, H, state_dim).

        Returns:
            Predicted return of shape (B, 1).
        """
        B = trajectory.shape[0]

        # (B, H, S) → (B, S, H) for Conv1d
        x = trajectory.permute(0, 2, 1)

        # Fixed dummy timestep (return model is not time-conditional,
        # but architecture uses time embedding for conditioning)
        t = torch.full((B,), 1000.0, device=trajectory.device)

        # Time embedding
        emb = self.map_emb(self.map_noise(t))  # (B, model_dim)

        # Down blocks
        for down_block in self.downs:
            x, _ = down_block(hidden_states=x, temb=emb)

        # Mid block (single ResBlock + Downsample)
        x = self.mid_res(x, emb)
        x = self.mid_down(x)

        # Head
        x = x.flatten(1)  # (B, mid_dim_2 * horizon')
        x = torch.cat([x, emb], dim=-1)  # (B, fc_dim + model_dim)

        return self.head(x)  # (B, 1)


# ---------------------------------------------------------------------------
# Transformer-based Return Model
# ---------------------------------------------------------------------------

@dataclass
class TransformerReturnModelConfig:
    """Configuration for TransformerReturnModel.

    Attributes:
        horizon: Trajectory length (number of timesteps).
        state_dim: Dimensionality of state observations.
        embedding_dim: Transformer hidden dimension.
        intermediate_size: SwiGLU intermediate dimension.
        num_layers: Number of transformer blocks.
        num_heads: Number of attention heads.
    """
    horizon: int = 48
    state_dim: int = 16
    embedding_dim: int = 128
    intermediate_size: int = 256
    num_layers: int = 4
    num_heads: int = 4


class TransformerReturnModel(nn.Module):
    """Transformer-based trajectory return predictor for CBD Aligner.

    Causal transformer that reads a state trajectory left-to-right and
    predicts the scalar return from the last token's representation.
    Reuses the same ``TransformerBlock`` architecture as the Decision
    Transformer (FlashAttention/SDPA, RoPE, QK-Norm, SwiGLU).

    Architecture:
        states (B, H, S) → project to embed_dim → causal TransformerBlock × N
        → RMSNorm → last token → Linear → scalar (B, 1)

    Why causal + last-token:
        - Causal attention: last position sees all previous positions
        - RoPE handles temporal positioning (no explicit timestep embedding)
        - Linear probe: standard for regression from transformer representations
        - ~2M params vs 47M for UNet version

    Args:
        config: TransformerReturnModelConfig with model hyperparameters.
    """

    def __init__(self, config: TransformerReturnModelConfig) -> None:
        super().__init__()
        self.config = config

        from rlbidder.models.transformers import TransformerBlock, precompute_freqs_cis
        from rlbidder.models.networks import init_trunc_normal

        self.state_proj = nn.Linear(config.state_dim, config.embedding_dim)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                seq_len=config.horizon,
                embedding_dim=config.embedding_dim,
                intermediate_size=config.intermediate_size,
                num_heads=config.num_heads,
            )
            for _ in range(config.num_layers)
        ])

        self.output_norm = nn.RMSNorm(config.embedding_dim)

        # Linear probe: last token → scalar return
        self.head = nn.Linear(config.embedding_dim, 1)

        # RoPE frequencies
        freqs_cis = precompute_freqs_cis(
            dim=config.embedding_dim // config.num_heads,
            max_seq_len=config.horizon,
        )
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

        self.apply(lambda m: init_trunc_normal(m, std=0.02))

    def forward(self, trajectory: torch.Tensor) -> torch.Tensor:
        """Predict scalar return from a state trajectory.

        Args:
            trajectory: State trajectory of shape (B, H, state_dim).

        Returns:
            Predicted return of shape (B, 1).
        """
        B, H, S = trajectory.shape

        x = self.state_proj(trajectory)  # (B, H, embed_dim)

        freqs = self.freqs_cis[:H]
        for block in self.blocks:
            x = block(x, freqs_cis=freqs)

        x = self.output_norm(x)

        # Last-token prediction (causal → last token has full context)
        x = x[:, -1, :]  # (B, embed_dim)

        return self.head(x)  # (B, 1)
