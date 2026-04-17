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
from rlbidder.models.optim import clip_grad_norm_fast, fix_global_step_for_multi_optimizers, get_decay_and_no_decay_params
from rlbidder.models.transformers import DTInferenceBuffer
from rlbidder.state_universe.specs import get_state_spec
from rlbidder.state_universe.universe import StateUniverse


class CBDModel(L.LightningModule):
    """Lightning module for CBD-Completer training.

    This wraps the CBDDiffuser model and handles:
    - Dual optimizer setup (UNet + IDM)
    - Training loop with logging
    - Validation with online evaluation
    - Checkpoint saving/loading with scalers

    Args:
        state_spec_name: Name of state spec (e.g. auctionnet_16, auctionnet_26).
        state_dim: Optional override; if None, derived from state_spec.active_dim.
        action_dim: Dimensionality of actions.
        seq_len: Sequence length (horizon).
        embedding_dim: Hidden dimension for UNet.
        lr: Learning rate for both optimizers.
        use_lr_scheduler: Whether to use learning rate scheduling.
        lr_warmup_steps: Number of warmup steps.
        lr_constant_steps: Number of constant LR steps before decay.
        lr_min: Minimum learning rate.
        num_inference_steps: Number of Euler steps for FM inference.
    """

    def __init__(
        self,
        state_spec_name: str = "auctionnet_16",
        state_dim: int | None = None,
        action_dim: int = 1,
        seq_len: int = NUM_TICKS,
        embedding_dim: int = 128,
        condition_dropout: float = 0.25,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        num_inference_steps: int = 10,
        fm_beta_alpha: float = 1.5,
        target_return: float = 1.0,
        target_entropy: float = -0.5,
        alpha_init_value: float = 0.1,
        idm_bc_alpha: float = 1.0,
        w_idm: float = 0.1,
        idm_hidden_dim: int = 256,
        idm_std_softplus_bias: float = 1.38,
        aligner_lambda: float = 0.1,
        return_model_dir: str | None = None,
        return_model_checkpoint_file: str = "best.ckpt",
        val_use_aligner: bool = False,
        grad_clip_norm: float | None = 1.0,
    ) -> None:
        super().__init__()
        spec = get_state_spec(state_spec_name)
        self.state_universe = StateUniverse(spec)
        effective_state_dim = state_dim if state_dim is not None else self.state_universe.active_dim
        state_dim = effective_state_dim
        self.save_hyperparameters()

        # Build config and model
        config = CBDConfig(
            horizon=seq_len,
            state_dim=effective_state_dim,
            action_dim=action_dim,
            embedding_dim=embedding_dim,
            condition_dropout=condition_dropout,
            num_inference_steps=num_inference_steps,
            fm_beta_alpha=fm_beta_alpha,
            target_entropy=target_entropy,
            alpha_init_value=alpha_init_value,
            idm_bc_alpha=idm_bc_alpha,
            w_idm=w_idm,
            idm_hidden_dim=idm_hidden_dim,
            idm_std_softplus_bias=idm_std_softplus_bias,
            aligner_lambda=aligner_lambda,
        )
        self.diffuser = CBDDiffuser(config)

        # Weight init is handled inside CBDDiffuser.__init__

        # Scalers placeholder, set by datamodule
        self.scalers = None

        # Manual optimization for dual optimizers
        self.automatic_optimization = False

    def configure_optimizers(self):
        """Configure separate optimizers for UNet and IDM."""
        unet_decay, unet_no_decay = get_decay_and_no_decay_params(self.diffuser.unet)
        opt_unet = optim.AdamW(
            [
                {"params": unet_decay, "weight_decay": self.hparams.weight_decay},
                {"params": unet_no_decay, "weight_decay": 0.0},
            ],
            lr=self.hparams.lr,
            betas=(0.9, 0.995),
            weight_decay=0.0,
            fused=True,
        )
        idm_decay, idm_no_decay = get_decay_and_no_decay_params(self.diffuser.idm)
        opt_idm = optim.AdamW(
            [
                {"params": idm_decay, "weight_decay": self.hparams.weight_decay},
                {"params": idm_no_decay, "weight_decay": 0.0},
            ],
            lr=self.hparams.lr,
            betas=(0.9, 0.995),
            weight_decay=0.0,
            fused=True,
        )
        # Alpha (entropy temperature) gets its own optimizer — no weight decay,
        # no shared momentum state with IDM weights.
        opt_alpha = optim.AdamW(
            self.diffuser.idm_alpha.parameters(),
            lr=self.hparams.lr,
            betas=(0.9, 0.995),
            weight_decay=0.0,
            fused=True,
        )

        return ({"optimizer": opt_unet}, {"optimizer": opt_idm}, {"optimizer": opt_alpha})

    def training_step(self, batch: tuple[torch.Tensor, ...], batch_idx: int) -> None:
        """Training step for CBD-Completer."""
        opt_unet, opt_idm, opt_alpha = self.optimizers()
        fix_global_step_for_multi_optimizers(self.trainer, opt_idm, opt_alpha)

        states, actions, returns_scalar, mask, score_rtgs = batch

        # Ensure returns has shape (B, 1)
        if returns_scalar.ndim == 1:
            returns_scalar = returns_scalar.unsqueeze(-1)

        # Zero gradients
        opt_unet.zero_grad(set_to_none=True)
        opt_idm.zero_grad(set_to_none=True)
        opt_alpha.zero_grad(set_to_none=True)

        # Compute loss
        loss, info = self.diffuser.compute_loss(
            states=states,
            actions=actions,
            returns=returns_scalar,
            mask=mask.bool(),
        )

        # Backward pass
        self.manual_backward(loss)

        # Clip UNet and IDM gradients separately
        if self.hparams.grad_clip_norm is not None:
            clip_grad_norm_fast(
                self.diffuser.unet.parameters(),
                max_norm=self.hparams.grad_clip_norm,
            )
            clip_grad_norm_fast(
                self.diffuser.idm.parameters(),
                max_norm=self.hparams.grad_clip_norm,
            )

        # Optimizer steps
        opt_unet.step()
        opt_idm.step()
        opt_alpha.step()

        # Logging
        with torch.no_grad():
            log_args = dict(on_step=True, on_epoch=False, prog_bar=True, logger=True)
            self.log_dict(
                {
                    "train/loss": loss.item(),
                    "train/diffusion_loss": info["diffusion_loss"].item(),
                    "train/idm_nll_loss": info["idm_nll_loss"].item(),
                    "train/idm_entropy": info["idm_entropy"].item(),
                    "train/idm_alpha": info["idm_alpha"].item(),
                    "train/idm_std": info["idm_std"].item(),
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
            val_return_model_path = None
            if self.hparams.val_use_aligner and self.hparams.return_model_dir is not None:
                val_return_model_path = (
                    Path(self.hparams.return_model_dir) / self.hparams.return_model_checkpoint_file
                )
            agent_config = (
                CBDBiddingAgent,
                "CBD",
                {
                    "model": self,
                    "target_return": self.hparams.target_return,
                    "aligner_lambda": self.hparams.aligner_lambda,
                    "return_model_path": val_return_model_path,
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

    def predict(
        self,
        states: np.ndarray,
        mask: np.ndarray,
        curr_pointer: int,
        target_return: float,
    ) -> np.ndarray:
        """Predict action for current timestep.

        Normalizes inputs, runs diffusion generation, and denormalizes action.
        Uses torch.no_grad() instead of torch.inference_mode() to allow
        the Aligner's gradient computation when enabled.

        Args:
            states: State history of shape (B, L, S).
            mask: Valid mask of shape (B, L).
            curr_pointer: Current timestep index in sequence.
            target_return: Normalized target return in [0, 1] (1.0 = best in dataset).

        Returns:
            Predicted action of shape (B,).
        """
        if self.training:
            raise RuntimeError("Cannot call predict in training mode. Use model.eval() before inference.")

        B, L, S = states.shape

        # Full pipeline matching training: scale + slice via StateUniverse -> minmax.
        # States come in as raw 27-dim from CBDBiddingAgent.
        # 1. Scale + slice via StateUniverse (same as DT/GAVE/GAS)
        states_t = self.state_universe.process_inference(states, device=self.device)
        states = states_t.cpu().numpy()
        # 2. MinMax normalize to [-1, 1] using dataset stats (CBD-specific)
        mm = self.scalers["minmax_stats"]
        S_min = np.asarray(mm["S_min"], dtype=np.float32)
        S_max = np.asarray(mm["S_max"], dtype=np.float32)
        den = np.maximum(S_max - S_min, 1e-6)
        states = 2.0 * ((states - S_min) / den) - 1.0
        states = states * mask[..., None]

        # Convert to tensors
        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)

        # CBD uses a single trajectory-level return condition y(τ), not per-timestep RTG
        ret = torch.full((B, 1), target_return, dtype=torch.float32, device=self.device)

        # Condition on observed states up to current pointer
        t_obs = min(curr_pointer + 1, L)
        observed_states = states_t[:, :t_obs, :]

        # Predict action via diffuser (aligner applied if set via set_aligner())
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
        """Load scalers from datamodule and attach to StateUniverse."""
        self.scalers = self.trainer.datamodule.scalers
        self.state_universe.attach_scaler(self.scalers["state_scaler"])

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Save scalers and state universe metadata with checkpoint."""
        if self.scalers is None:
            raise ValueError("Scalers missing: fit first or assign scalers before saving.")
        checkpoint["scalers"] = self.scalers
        checkpoint["state_processor_meta"] = self.state_universe.get_metadata()

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Load scalers and state universe from checkpoint."""
        self.scalers = checkpoint["scalers"]
        meta = checkpoint["state_processor_meta"]
        self.state_universe = StateUniverse.from_metadata(meta)
        self.state_universe.attach_scaler(self.scalers["state_scaler"])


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
        target_return: Normalized target return in [0, 1] (1.0 = best in dataset).
        return_model_path: Path to trained TrajectoryReturnModel checkpoint (.pt).
            If provided, enables the Aligner for gradient-based trajectory refinement
            at inference (Paper Eq. 14). If None, uses CBD-Completer only.
        num_inference_steps: Override the number of inference steps from the checkpoint.
            For FM checkpoints, overrides Euler steps (e.g. 5, 10, 20).
            For DDPM checkpoints, overrides DDIM steps. If None, uses checkpoint value.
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
        target_return: float = 1.0,
        return_model_path: str | Path | None = None,
        aligner_lambda: float = 0.5,
        num_inference_steps: int | None = None,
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

        # Override inference steps if requested (without retraining)
        if num_inference_steps is not None:
            self.model.diffuser.config.num_inference_steps = num_inference_steps
            self.model.diffuser.fm_scheduler.num_inference_steps = num_inference_steps

        self.target_return = target_return

        # Load and attach Aligner (trajectory return model) if provided
        if return_model_path is not None:
            return_model = self._load_return_model(return_model_path, device)
            self.model.diffuser.config.aligner_lambda = aligner_lambda
            self.model.diffuser.set_aligner(return_model)

    @staticmethod
    def _load_return_model(path: str | Path, device: str) -> torch.nn.Module:
        """Load return model from Lightning checkpoint (.ckpt)."""
        from rlbidder.agents.return_model import ReturnModelModule
        lit_model = ReturnModelModule.load_from_checkpoint(
            str(path), map_location=device, weights_only=False,
        )
        model = lit_model.model
        model.to(device)
        return model

    def reset_buffers(self) -> None:
        """Reset inference buffers.

        Buffer stores raw 27-dim states; model.predict does scale + slice + minmax.
        """
        batch_size = self.num_advertisers
        seq_len = self.model.hparams.seq_len
        action_dim = self.model.hparams.action_dim
        # Use full universe dim for raw states (scale/slice via StateUniverse in model.predict)
        full_state_dim = self.model.state_universe.state_dim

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
            state_universe=self.model.state_universe,
            total_ticks=NUM_TICKS,
        )

        self.buffer.append(
            state_t=raw_states,
            rtg_t=np.zeros(self.num_advertisers, dtype=np.float32),
            t_t=timeStepIndex,
            action_prev=self.last_action if timeStepIndex > 0 else None,
        )

        seq_states, _, _, _, seq_mask = self.buffer.pack()
        curr_pointer = min(len(self.buffer) - 1, self.model.hparams.seq_len - 1)

        alpha = self.model.predict(
            states=seq_states,
            mask=seq_mask,
            curr_pointer=curr_pointer,
            target_return=self.target_return,
        )

        assert alpha.ndim == 1
        self.last_action[:] = alpha[:, None]

        # Return alpha (callers compute bids as alpha * pValues per BaseBiddingAgent)
        return alpha[None, :].clip(min=0.0)
