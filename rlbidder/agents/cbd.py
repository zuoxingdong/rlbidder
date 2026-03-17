"""CBD-Completer Agent for Auto-Bidding.

This module provides the Lightning training module and bidding agent for
the CBD-Completer method. It follows the same patterns as the DT agent
for consistency within the rlbidder library.

CBD-Completer uses diffusion models for trajectory generation combined
with inverse dynamics for action prediction. The model is trained on
offline trajectory data and can be deployed for online bidding.
"""

from __future__ import annotations

from pathlib import Path

import lightning as L
import numpy as np
import polars as pl
import torch
import torch.optim as optim

from rlbidder.agents.base import BaseBiddingAgent
from rlbidder.agents.get_baseline_agent_configs import get_baseline_agent_configs
from rlbidder.constants import DEFAULT_SEED, NUM_TICKS
from rlbidder.evaluation import summarize_agent_scores
from rlbidder.models.diffusion import CBDConfig, CBDDiffuser
from rlbidder.models.networks import init_trunc_normal
from rlbidder.models.optim import (
    LinearWarmupConstantCosineAnnealingLR,
    fix_global_step_for_multi_optimizers,
)
from rlbidder.models.transformers import DTInferenceBuffer
from rlbidder.state_universe.config import DEFAULT_CONFIG
from rlbidder.state_universe.specs import get_state_spec


class CBDModel(L.LightningModule):
    """Lightning module for CBD-Completer training.

    This wraps the CBDDiffuser model and handles:
    - Dual optimizer setup (UNet + IDM)
    - Training loop with logging
    - Validation with online evaluation
    - Checkpoint saving/loading with scalers

    Args:
        state_spec_name: Name of state spec (e.g. auctionnet_17, auctionnet_27).
        state_dim: Optional override; if None, derived from state_spec.active_dim.
        action_dim: Dimensionality of actions.
        seq_len: Sequence length (horizon).
        embedding_dim: Hidden dimension for UNet.
        lr: Learning rate for both optimizers.
        use_lr_scheduler: Whether to use learning rate scheduling.
        lr_warmup_steps: Number of warmup steps.
        lr_constant_steps: Number of constant LR steps before decay.
        lr_min: Minimum learning rate.
        num_train_timesteps: Number of diffusion timesteps.
        num_inference_steps: Number of DDIM inference steps.
        condition_dropout: Dropout rate for returns conditioning.
    """

    def __init__(
        self,
        state_spec_name: str = "auctionnet_17",
        state_dim: int | None = None,
        action_dim: int = 1,
        seq_len: int = NUM_TICKS,
        embedding_dim: int = 128,
        lr: float = 1e-4,
        use_lr_scheduler: bool = False,
        lr_warmup_steps: int = 50_000,
        lr_constant_steps: int = 300_000,
        lr_min: float = 1e-8,
        num_train_timesteps: int = 10,
        num_inference_steps: int = 5,
        condition_dropout: float = 0.25,
    ) -> None:
        super().__init__()
        spec = get_state_spec(state_spec_name)
        effective_state_dim = state_dim if state_dim is not None else spec.active_dim
        state_dim = effective_state_dim
        self.save_hyperparameters()

        # Build config and model
        config = CBDConfig(
            horizon=seq_len,
            state_dim=effective_state_dim,
            action_dim=action_dim,
            embedding_dim=embedding_dim,
            condition_dropout=condition_dropout,
            num_train_timesteps=num_train_timesteps,
            num_inference_steps=num_inference_steps,
        )
        self.diffuser = CBDDiffuser(config)

        # Initialize weights
        self.apply(lambda m: init_trunc_normal(m, std=0.02))

        # Scalers placeholder, set by datamodule
        self.scalers = None

        # Manual optimization for dual optimizers
        self.automatic_optimization = False

    def configure_optimizers(self):
        """Configure separate optimizers for UNet and IDM."""
        opt_unet = optim.AdamW(
            self.diffuser.unet.parameters(),
            lr=self.hparams.lr,
            betas=(0.9, 0.995),
            weight_decay=0.0,
            fused=True,
        )
        opt_idm = optim.AdamW(
            self.diffuser.idm.parameters(),
            lr=self.hparams.lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
            fused=True,
        )

        if not self.hparams.use_lr_scheduler:
            return ({"optimizer": opt_unet}, {"optimizer": opt_idm})

        sch_unet = LinearWarmupConstantCosineAnnealingLR(
            optimizer=opt_unet,
            warmup_epochs=self.hparams.lr_warmup_steps,
            max_epochs=self.trainer.max_steps,
            constant_epochs=self.hparams.lr_constant_steps,
            warmup_start_lr=self.hparams.lr_min,
            eta_min=self.hparams.lr_min,
            last_epoch=-1,
        )
        return (
            {"optimizer": opt_unet, "lr_scheduler": {"scheduler": sch_unet}},
            {"optimizer": opt_idm},
        )

    def training_step(self, batch: tuple[torch.Tensor, ...], batch_idx: int) -> None:
        """Training step for CBD-Completer."""
        opt_unet, opt_idm = self.optimizers()
        fix_global_step_for_multi_optimizers(self.trainer, opt_idm)

        states, actions, returns_scalar, mask = batch

        # Ensure returns has shape (B, 1)
        if returns_scalar.ndim == 1:
            returns_scalar = returns_scalar.unsqueeze(-1)

        # Zero gradients
        opt_unet.zero_grad(set_to_none=True)
        opt_idm.zero_grad(set_to_none=True)

        # Compute loss
        loss, info = self.diffuser.compute_loss(
            states=states,
            actions=actions,
            returns=returns_scalar,
            mask=mask.bool(),
        )

        # Backward pass
        self.manual_backward(loss)

        # Optimizer steps
        opt_unet.step()
        opt_idm.step()

        # Logging
        with torch.no_grad():
            log_args = dict(on_step=True, on_epoch=False, prog_bar=True, logger=True)
            self.log_dict(
                {
                    "train/loss": loss.item(),
                    "train/diffusion_loss": info["diffusion_loss"].item(),
                    "train/idm_loss": info["idm_loss"].item(),
                    "train/observed_len": float(info["observed_len"]),
                    "train/lr": float(opt_unet.param_groups[0]["lr"]),
                    "global_step": self.global_step,
                },
                **log_args,
            )

    def validation_step(self, batch, batch_idx: int) -> None:
        """No-op validation step to trigger on_validation_epoch_end."""
        return None

    def on_validation_epoch_end(self) -> None:
        """Run online evaluation on validation periods."""
        mean_returns = 0.0
        mean_score = 0.0
        mean_budget_spent_ratio = 0.0

        if self.trainer.is_global_zero:
            agent_config = (
                CBDBiddingAgent,
                "CBD",
                {
                    "model": self,
                    "target_rtg": 1.0 / 10.0,
                },
                {},
            )
            all_agent_configs = get_baseline_agent_configs(seed=DEFAULT_SEED)
            with torch.inference_mode():
                (
                    df_campaign_reports,
                    df_agent_summaries,
                    auction_histories,
                    agents,
                ) = self.trainer.datamodule.evaluator.evaluate(
                    control_agent_configs=agent_config,
                    all_agent_configs=all_agent_configs,
                    budget_ratio=1.0,
                    cpa_ratio=1.0,
                )
                df_val = (
                    summarize_agent_scores(df_agent_summaries, use_best_advertiser=False)
                    .filter(pl.col("agent_name") == "CBD")
                )
                mean_returns = float(df_val.select("mean_returns").item())
                mean_score = float(df_val.select("mean_score").item())
                mean_budget_spent_ratio = float(df_val.select("mean_budget_spent_ratio").item())

        # Broadcast metrics from rank 0 to all ranks
        vals = torch.tensor(
            [mean_returns, mean_score, mean_budget_spent_ratio],
            dtype=torch.float32,
            device=self.device,
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            vals = self.trainer.strategy.broadcast(vals, src=0)
        mean_returns, mean_score, mean_budget_spent_ratio = [float(x) for x in vals.tolist()]

        self.log_dict(
            {
                "val/mean_returns": mean_returns,
                "val/mean_score": mean_score,
                "val/mean_budget_spent_ratio": mean_budget_spent_ratio,
            },
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )

    @torch.inference_mode()
    def predict(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rtgs: np.ndarray,
        time_steps: np.ndarray,
        mask: np.ndarray,
        curr_pointer: int,
    ) -> np.ndarray:
        """Predict action for current timestep.

        Normalizes inputs, runs diffusion generation, and denormalizes action.

        Args:
            states: State history of shape (B, L, S).
            actions: Action history of shape (B, L, A) (unused, for API compat).
            rtgs: Returns-to-go of shape (B, L) or (B, L, 1).
            time_steps: Timestep indices (unused).
            mask: Valid mask of shape (B, L).
            curr_pointer: Current timestep index in sequence.

        Returns:
            Predicted action of shape (B,).
        """
        if self.training:
            raise RuntimeError("Cannot call predict in training mode. Use model.eval() before inference.")

        B, L, S = states.shape

        # Full pipeline matching training: state_scaler -> slice to spec -> minmax.
        # States come in as raw 27-dim from CBDBiddingAgent (no StateProcessor).
        # 1. State scaler (full universe dim)
        states = self.scalers["state_scaler"].transform(
            states.reshape(-1, S)
        ).reshape(B, L, S)
        # 2. Slice to spec (same as DDDataset)
        state_spec_name = self.hparams.get("state_spec_name")
        if state_spec_name is not None:
            spec = get_state_spec(state_spec_name)
            indices = np.array(spec.indices_in(DEFAULT_CONFIG))
            states = states[..., indices]
        # 3. MinMax normalize to [-1, 1] using dataset stats
        mm = self.scalers["minmax_stats"]
        S_min = np.asarray(mm["S_min"], dtype=np.float32)
        S_max = np.asarray(mm["S_max"], dtype=np.float32)
        den = np.maximum(S_max - S_min, 1e-6)
        states = 2.0 * ((states - S_min) / den) - 1.0
        states = states * mask[..., None]

        # Convert to tensors
        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        rtgs_t = torch.as_tensor(rtgs, dtype=torch.float32, device=self.device)

        # Get RTG for current position
        if rtgs_t.ndim == 2:
            ret = rtgs_t[:, curr_pointer:curr_pointer+1]
        else:
            ret = rtgs_t[:, curr_pointer:curr_pointer+1, 0:1]
        if ret.ndim == 1:
            ret = ret.unsqueeze(-1)

        # Condition on observed states up to current pointer
        t_obs = min(curr_pointer + 1, L)
        observed_states = states_t[:, :t_obs, :]

        # Predict action via diffuser (completer only, no aligner)
        action = self.diffuser.predict_action(
            observed_states=observed_states,
            returns=ret,
            current_timestep=curr_pointer,
        )

        # Denormalize action
        a_pred = action.detach().cpu().numpy()
        a_raw = self.scalers["action_scaler"].inverse_transform(
            a_pred.reshape(-1, 1)
        ).reshape(a_pred.shape)

        return a_raw.squeeze(-1)

    def on_fit_start(self) -> None:
        """Load scalers from datamodule."""
        self.scalers = self.trainer.datamodule.scalers

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Save scalers with checkpoint."""
        if self.scalers is None:
            raise ValueError("Scalers missing: fit first or assign scalers before saving.")
        checkpoint["scalers"] = self.scalers

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Load scalers from checkpoint."""
        self.scalers = checkpoint["scalers"]


class CBDBiddingAgent(BaseBiddingAgent):
    """Bidding agent using CBD-Completer model.

    This agent wraps a trained CBDModel for online bidding evaluation.
    It maintains an inference buffer for state history and uses the
    diffuser to predict bidding multipliers.

    Args:
        adv_indicies: Advertiser indices.
        budget: Budget per advertiser.
        cpa: CPA target per advertiser.
        category: Category per advertiser.
        name: Agent name.
        model_dir: Directory containing checkpoint.
        checkpoint_file: Checkpoint filename.
        state_dim: State dimension (for loading).
        model: Pre-loaded model instance (alternative to model_dir).
        target_rtg: Target return-to-go for inference.
    """

    def __init__(
        self,
        adv_indicies: list[int] | np.ndarray,
        budget: list[float] | np.ndarray,
        cpa: list[float] | np.ndarray,
        category: list[int] | np.ndarray,
        name: str = "CBD",
        model_dir: str | Path | None = None,
        checkpoint_file: str = "best.ckpt",
        state_dim: int | None = None,
        model: CBDModel | None = None,
        target_rtg: float = 1.0 / 10.0,
    ) -> None:
        super().__init__(adv_indicies, budget, cpa, category, name)

        if not ((model_dir is None) ^ (model is None)):
            raise ValueError("Provide exactly one of model_dir or model.")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if model is not None:
            self.model = model
        else:
            self.model = CBDModel.load_from_checkpoint(
                Path(model_dir) / checkpoint_file,
                map_location=device,
                weights_only=False,
                state_dim=state_dim,
                action_dim=1,
            )
        self.model.eval()

        self.target_rtg = target_rtg

    def reset_buffers(self) -> None:
        """Reset inference buffers.

        Buffer stores raw 27-dim states; model.predict does scale + slice + minmax.
        """
        batch_size = self.num_advertisers
        seq_len = self.model.hparams.seq_len
        action_dim = self.model.hparams.action_dim
        # Use full universe dim for raw states (scale/slice happens in model.predict)
        full_state_dim = DEFAULT_CONFIG.dimension

        self.buffer = DTInferenceBuffer(
            B=batch_size,
            L=seq_len,
            state_dim=full_state_dim,
            action_dim=action_dim,
            dtype=np.float32,
        )
        # Track last predicted action for teacher forcing
        self.last_action = np.zeros((batch_size, action_dim), dtype=np.float32)

    def reset(self, budget=None, cpa=None, budget_ratio=None, cpa_ratio=None) -> None:
        """Reset agent state."""
        super().reset(budget=budget, cpa=cpa, budget_ratio=budget_ratio, cpa_ratio=cpa_ratio)
        self.reset_buffers()

    def bidding(
        self,
        timeStepIndex: int,
        pValues: np.ndarray,
        pValueSigmas: np.ndarray,
        auction_history,
    ) -> np.ndarray:
        """Compute bids for current auction.

        Args:
            timeStepIndex: Current timestep (0-indexed).
            pValues: Predicted values of shape (num_opportunities, num_advertisers).
            pValueSigmas: Value uncertainties.
            auction_history: History object with auction data.

        Returns:
            Bids of shape (num_opportunities, num_advertisers).
        """
        from rlbidder.models.utils import extract_state_features

        raw_states = extract_state_features(
            adv_indices=self.adv_indicies,
            timeStepIndex=timeStepIndex,
            budget=self.budget,
            remaining_budget=self.remaining_budget,
            auction_history=auction_history,
            pValues=pValues,
            total_ticks=NUM_TICKS,
        )

        # Pass raw 27-dim to buffer; model.predict does state_scaler + slice + minmax
        # (matches training pipeline and odev/cbd flow)
        current_rtg = np.full((self.num_advertisers,), self.target_rtg, dtype=np.float32)

        self.buffer.append(
            state_t=raw_states,
            rtg_t=current_rtg,
            t_t=timeStepIndex,
            action_prev=self.last_action if timeStepIndex > 0 else None,
        )

        seq_states, seq_actions, seq_rtgs, seq_timesteps, seq_mask = self.buffer.pack()
        curr_pointer = min(len(self.buffer) - 1, self.model.hparams.seq_len - 1)

        alpha = self.model.predict(
            states=seq_states,
            actions=seq_actions,
            rtgs=seq_rtgs,
            time_steps=seq_timesteps,
            mask=seq_mask,
            curr_pointer=curr_pointer,
        )

        assert alpha.ndim == 1
        self.last_action[:] = alpha[:, None]

        # Return alpha (callers compute bids as alpha * pValues per BaseBiddingAgent)
        return alpha[None, :].clip(min=0.0)
