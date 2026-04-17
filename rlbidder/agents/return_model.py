"""Return Model Lightning Module for CBD Aligner.

Wraps TrajectoryReturnModel or TransformerReturnModel as a LightningModule
with trajectory-level validation using ranking metrics (Spearman ρ).

The return model predicts scalar returns from state trajectories.
It's trained separately and used by the CBD Aligner at inference to
refine generated trajectories via gradient-based optimization (Eq. 14).
"""

from __future__ import annotations

from pathlib import Path

import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, random_split

from rlbidder.constants import DEFAULT_SEED, NUM_TICKS
from rlbidder.data.dd_dataset import DDDataset
from rlbidder.models.diffusion import (
    ReturnModelConfig,
    TrajectoryReturnModel,
    TransformerReturnModelConfig,
    TransformerReturnModel,
)


class ReturnModelModule(L.LightningModule):
    """Lightning module for trajectory return model training.

    Supports two architectures:
    - "transformer": Causal transformer with RoPE + last-token linear probe (~660K params)
    - "unet": HalfJannerUNet1d matching the original CBD paper (~47M params)

    Validation uses Spearman rank correlation (most important for aligner gradient direction)
    with early stopping and checkpointing based on val/spearman.

    Args:
        model_type: Architecture type ("transformer" or "unet").
        state_dim: Dimensionality of state observations.
        seq_len: Trajectory horizon length.
        lr: Learning rate.
        weight_decay: AdamW weight decay.
        embedding_dim: Transformer hidden dim (transformer only).
        intermediate_size: SwiGLU intermediate dim (transformer only).
        num_layers: Number of transformer blocks (transformer only).
        num_heads: Number of attention heads (transformer only).
        dropout: Dropout rate (transformer only).
        model_dim: Base channel dim (unet only).
        dim_mults: Channel multipliers (unet only).
    """

    def __init__(
        self,
        model_type: str = "transformer",
        state_dim: int = 16,
        seq_len: int = NUM_TICKS,
        lr: float = 2e-4,
        weight_decay: float = 1e-4,
        # Transformer params
        embedding_dim: int = 128,
        intermediate_size: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        # UNet params
        model_dim: int = 128,
        dim_mults: tuple[int, ...] = (1, 2, 2, 2),
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        if model_type == "transformer":
            config = TransformerReturnModelConfig(
                horizon=seq_len,
                state_dim=state_dim,
                embedding_dim=embedding_dim,
                intermediate_size=intermediate_size,
                num_layers=num_layers,
                num_heads=num_heads,
            )
            self.model = TransformerReturnModel(config)
        elif model_type == "unet":
            config = ReturnModelConfig(
                horizon=seq_len,
                state_dim=state_dim,
                model_dim=model_dim,
                dim_mults=dim_mults,
            )
            self.model = TrajectoryReturnModel(config)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        # Collect validation outputs for epoch-level ranking metrics
        self._val_preds: list[torch.Tensor] = []
        self._val_targets: list[torch.Tensor] = []

    def configure_optimizers(self):
        return optim.AdamW(
            self.model.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
            fused=True,
        )

    def training_step(self, batch: tuple, batch_idx: int) -> torch.Tensor:
        states, actions, returns, masks, _ = batch
        returns = returns.unsqueeze(-1) if returns.ndim == 1 else returns
        pred = self.model(states)
        loss = F.mse_loss(pred, returns)
        self.log("train/loss", loss, on_step=True, on_epoch=False, prog_bar=True)
        return loss

    def validation_step(self, batch: tuple, batch_idx: int) -> None:
        states, actions, returns, masks, _ = batch
        returns = returns.unsqueeze(-1) if returns.ndim == 1 else returns
        pred = self.model(states)
        self._val_preds.append(pred.detach().cpu())
        self._val_targets.append(returns.detach().cpu())

    def on_validation_epoch_end(self) -> None:
        if not self._val_preds:
            return

        preds = torch.cat(self._val_preds).float().numpy().flatten()
        targets = torch.cat(self._val_targets).float().numpy().flatten()
        self._val_preds.clear()
        self._val_targets.clear()

        # Ranking metrics (most important for aligner)
        spearman_rho = float(spearmanr(preds, targets).statistic) if len(preds) > 2 else 0.0

        # Top-10% recall
        k = max(1, int(len(targets) * 0.1))
        top_k_true = set(np.argsort(targets)[-k:])
        top_k_pred = set(np.argsort(preds)[-k:])
        top10_recall = len(top_k_true & top_k_pred) / k

        # Regression
        mae = float(np.abs(preds - targets).mean())

        self.log_dict(
            {
                "val/spearman": spearman_rho,
                "val/top10_recall": top10_recall,
                "val/mae": mae,
            },
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )


class ReturnModelDataModule(L.LightningDataModule):
    """Data module for return model training with train/val trajectory split."""

    def __init__(
        self,
        dd_traj_path: str | Path,
        seq_len: int = NUM_TICKS,
        batch_size: int = 512,
        val_fraction: float = 0.1,
        seed: int = DEFAULT_SEED,
        num_workers: int = 4,
        state_spec_name: str | None = None,
    ) -> None:
        super().__init__()
        self.dd_traj_path = str(dd_traj_path)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.val_fraction = val_fraction
        self.seed = seed
        self.num_workers = num_workers
        self.state_spec_name = state_spec_name

    def setup(self, stage: str = "fit") -> None:
        if hasattr(self, "train_dataset"):
            return  # already set up
        full_dataset = DDDataset(
            traj_path=self.dd_traj_path,
            seq_len=self.seq_len,
            normalize_states=True,
            state_spec_name=self.state_spec_name,
        )
        self.state_dim = full_dataset.states.shape[-1]

        n_val = int(len(full_dataset) * self.val_fraction)
        n_train = len(full_dataset) - n_val
        self.train_dataset, self.val_dataset = random_split(
            full_dataset,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(self.seed),
        )

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True if self.num_workers > 0 else False,
        )
