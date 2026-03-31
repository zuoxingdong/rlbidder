import math
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import torch
import torch.optim as optim

from rlbidder.agents.base import BaseBiddingAgent
from rlbidder.agents.logging_mixin import TrainingLogMixin
from rlbidder.constants import NUM_TICKS
from rlbidder.models.distributions import BiasedSoftplusNormal
from rlbidder.models.networks import LearnableScalar, NormalHead, init_trunc_normal
from rlbidder.models.optim import (
    LinearWarmupConstantCosineAnnealingLR,
    clip_grad_norm_fast,
    fix_global_step_for_multi_optimizers,
    get_decay_and_no_decay_params,
)
from rlbidder.models.transformers import DecisionTransformer, DTInferenceBuffer
from rlbidder.models.utils import extract_state_features, masked_mean
from rlbidder.state_universe.universe import StateUniverse
from rlbidder.state_universe.specs import get_state_spec


class DTModel(TrainingLogMixin, L.LightningModule):
    def __init__(
        self,
        state_dim: int | None = None,
        action_dim: int = 1,
        seq_len: int = 20,
        episode_len: int = NUM_TICKS,
        embedding_dim: int = 512,
        intermediate_size: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        rtg_scale: float = 46.0,  # scale for returns-to-go
        target_rtg: float = 2.0,  # target return-to-go for evaluation
        target_entropy: float | None = -0.5,  # Target entropy for SAC-style entropy regularization
        alpha_init_value: float = 0.5,
        use_lr_scheduler: bool = True,
        lr_warmup_steps: int = 50_000,  # Number of warmup steps
        lr_constant_steps: int = 300_000,  # Number of constant steps
        lr_min: float = 1e-8,  # Minimum learning rate
        actor_grad_clip_norm: float = 10.0,
        mean_l2_coeff: float = 0.00001,
        std_l2_coeff: float = 0.0001,
        std_softplus_bias: float = 1.38,
        bc_alpha: float = 0.1,
        val_metric: str = "mean_score",
        state_spec_name: str = "auctionnet_16",
        reward_type: str = "sparse",  # "sparse" | "dense" — must match dataset build
    ):
        super().__init__()
        self.save_hyperparameters()

        spec = get_state_spec(state_spec_name)
        self.state_universe = StateUniverse(spec)
        active_dim = state_dim if state_dim is not None else self.state_universe.active_dim

        self.model = DecisionTransformer(
            state_dim=active_dim,
            action_dim=action_dim,
            seq_len=seq_len,
            episode_len=episode_len,
            embedding_dim=embedding_dim,
            intermediate_size=intermediate_size,
            num_layers=num_layers,
            num_heads=num_heads,
        )
        self.action_head = NormalHead(
            in_features=embedding_dim,
            out_features=action_dim,
            std_softplus_bias=std_softplus_bias,
            std_softplus_min=1e-2,
        )
        self.model.apply(lambda m: init_trunc_normal(m, std=0.02))

        # Learnable alpha for entropy regularization
        self.alpha = LearnableScalar(
            init_value=math.log(alpha_init_value),  # Initial value in log space
            log_space=True,
            min_log_value=math.log(1e-6),  # Minimum log alpha value
            max_log_value=math.log(1e9),   # Maximum log alpha value
        )

        # Placeholder for scalers
        # These will be set during training or loaded from checkpoint
        self.scalers = None

        # Enable manual optimization for custom update order
        self.automatic_optimization = False
        
    def configure_optimizers(self):
        # NOTE: Beta2=0.95, see https://github.com/facebookresearch/mae/issues/184#issuecomment-1861673795
        # we follow Qwen style
        # - https://arxiv.org/pdf/2308.12966v1#page=4.79
        # - https://arxiv.org/pdf/2309.16609#page=10.03
        # Build param groups via reusable helper
        decay_params, no_decay_params = get_decay_and_no_decay_params(self.model, self.action_head)

        opt_dt = optim.AdamW(
            [
                {"params": decay_params, "weight_decay": self.hparams.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=self.hparams.lr,
            betas=(0.9, 0.995),
            weight_decay=0.0,  # decay is set in param groups
            fused=True,
        )
        opt_alpha = optim.AdamW(
            self.alpha.parameters(),
            lr=self.hparams.lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
            fused=True,
        )
        if not self.hparams.use_lr_scheduler:
            return (
                {"optimizer": opt_dt},
                {"optimizer": opt_alpha},
            )
        
        # NOTE: we use WSD style (https://arxiv.org/pdf/2410.05192#page=5.35)
        sch_dt = LinearWarmupConstantCosineAnnealingLR(
            optimizer=opt_dt,
            warmup_epochs=self.hparams.lr_warmup_steps,
            max_epochs=self.trainer.max_steps,
            constant_epochs=self.hparams.lr_constant_steps,
            warmup_start_lr=self.hparams.lr_min,
            eta_min=self.hparams.lr_min,
            last_epoch=-1,
        )
        return (
            {"optimizer": opt_dt, "lr_scheduler": {"scheduler": sch_dt}},
            {"optimizer": opt_alpha},
        )
    
    def training_step(self, batch: tuple[torch.Tensor, ...], batch_idx: int) -> None:
        opt_dt, opt_alpha = self.optimizers()
        sch_dt = self.lr_schedulers() if self.hparams.use_lr_scheduler else None
        fix_global_step_for_multi_optimizers(self.trainer, opt_alpha)

        states, actions, rewards, penalties, dones, rtgs, time_steps, mask = batch

        states = self.state_universe.process_training(states)

        # Mask out padding timesteps
        time_steps = time_steps.masked_fill(~mask.to(torch.bool), 0)
        scaled_rtgs = rtgs / self.hparams.rtg_scale
        
        r_out, s_out, a_out = self.model(
            states=states,
            actions=actions,
            returns_to_go=scaled_rtgs[..., :-1],
            time_steps=time_steps,
        )
        mean, std = self.action_head(s_out)
        
        dist = BiasedSoftplusNormal(
            loc=mean,
            scale=std,
            # bias=1.0,
            safe_bound_eps=1e-6,
        )
        bc_logprob = dist.log_prob(actions).squeeze(-1)  # (batch_size, seq_len)
        # # NOTE: analytic LogNormal entropy depends on μ -> pushes μ upward (bigger actions)
        # entropy = dist.entropy().squeeze(-1)
        pi_actions, pi_logprobs = dist.rsample_and_log_prob()  # (batch_size, seq_len)
        pi_logprobs = pi_logprobs.squeeze(-1)
        # MC estimate of entropy
        entropy = -pi_logprobs
        alpha, log_alpha = self.alpha(return_log=True)

        actor_loss = -(self.hparams.bc_alpha * bc_logprob + alpha.detach() * entropy)
        actor_loss = masked_mean(mask, actor_loss)

        # Separate mean/std magnitude regularization
        mean_l2 = masked_mean(mask, (mean ** 2).squeeze(-1))
        std_l2 = masked_mean(mask, (std ** 2).squeeze(-1))
        mean_l2_loss = self.hparams.mean_l2_coeff * mean_l2
        std_l2_loss = self.hparams.std_l2_coeff * std_l2

        # Total actor loss
        actor_total_loss = actor_loss + mean_l2_loss + std_l2_loss

        # Entropy loss (update alpha)
        # TODO: optimization in log_space of alpha to adapt faster, use raw alpha has too small loss scale
        alpha_loss = alpha * (entropy - self.hparams.target_entropy).detach()
        # alpha_loss = log_alpha * (entropy - self.hparams.target_entropy).detach()
        alpha_loss = masked_mean(mask, alpha_loss)

        # HACK: avoid incorrect gradient accumulation with multiple optimizers
        for opt in self.optimizers():
            opt.zero_grad(set_to_none=True)
        # Update actor parameters
        # single backward (disjoint grad params) -> slightly more efficient and memory-friendly
        self.manual_backward(actor_total_loss + alpha_loss)
        actor_grad_norm = clip_grad_norm_fast(
            self.model.parameters(),
            self.action_head.parameters(),
            max_norm=self.hparams.actor_grad_clip_norm,
            foreach=True,  # GPU efficient
        )
        opt_dt.step()
        opt_alpha.step()
        if sch_dt is not None:
            sch_dt.step()

        # Logging
        with torch.no_grad():
            # Lightweight logs
            log_args = dict(on_step=True, on_epoch=False, prog_bar=True, logger=True)
            self.log_dict(
                {
                    "train/alpha": alpha.item(),
                    "train/alpha_loss": alpha_loss.item(),
                    "train/entropy": masked_mean(mask, entropy).item(),
                    "train/mu": masked_mean(mask, mean.squeeze(-1)).item(),
                    "train/std": masked_mean(mask, std.squeeze(-1)).item(),
                    "train/actor_loss": actor_total_loss.item(),
                    "train/mean_l2_loss": mean_l2_loss.item(),
                    "train/std_l2_loss": std_l2_loss.item(),
                    "train/bc_log_prob": masked_mean(mask, bc_logprob).item(),
                    "train/actor_grad_norm": actor_grad_norm.item(),
                    "train/lr": float(opt_dt.param_groups[0]["lr"]),
                    "global_step": self.global_step,
                },
                **log_args,
            )

            if self._should_log_heavy():
                batch_size, seq_len, action_dim = actions.shape
                flat_mask = mask.detach().cpu().numpy().reshape(-1).astype(bool)
                target_scaled = actions.detach().float().cpu().numpy().reshape(-1, action_dim)[flat_mask]
                pred_scaled = pi_actions.detach().float().cpu().numpy().reshape(-1, action_dim)[flat_mask]
                self.log_raw_action_stats(target_scaled, pred_scaled, log_args)
                mu = mean.detach().float().cpu().numpy().reshape(-1, action_dim)[flat_mask]
                std_vals = std.detach().float().cpu().numpy().reshape(-1, action_dim)[flat_mask]
                self.log_dict(
                    {
                        "train/mu/mean": float(mu.mean()),
                        "train/mu/std": float(mu.std()),
                        "train/std/mean": float(std_vals.mean()),
                        "train/std/std": float(std_vals.std()),
                    },
                    **log_args,
                )

        # No return for manual optimization
        return None

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        # No-op: ensure validation loop runs so on_validation_epoch_end is called
        return None

    def on_validation_epoch_end(self) -> None:
        self.log_validation_metrics(
            DTBiddingAgent,
            "DT",
            {"model": self, "target_rtg": self.hparams.target_rtg},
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
        # Prevent accidental training-mode inference
        if self.training:
            raise RuntimeError("Cannot call predict in training mode. Use model.eval() before inference.")

        states = self.state_universe.process_inference(states, device=self.device)

        # Scale actions similarly to states
        batch_size, seq_len, action_dim = actions.shape
        actions = (
            self.scalers["action_scaler"]
            .transform(actions.reshape(-1, action_dim))
            .reshape(batch_size, seq_len, action_dim)
        )
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        rtgs = torch.as_tensor(rtgs, dtype=torch.float32, device=self.device)
        time_steps = torch.as_tensor(time_steps, dtype=torch.int64, device=self.device)
        mask = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
        # NOTE: do not use reward scaler as RTGs already been scaled in bidding step

        states = states * mask[..., None]
        actions = actions * mask[..., None]
        rtgs = rtgs * mask
        
        r_out, s_out, a_out = self.model(
            states=states,
            actions=actions,
            returns_to_go=rtgs,
            time_steps=time_steps,
        )
        mean, std = self.action_head(s_out)
        dist = BiasedSoftplusNormal(
            loc=mean,
            scale=std,
            # bias=1.0,
            safe_bound_eps=1e-6,
        )
        pred_actions = dist.deterministic_sample

        # take out the action prediction based on the current pointer
        if curr_pointer < self.hparams.seq_len:
            pred_actions = pred_actions[:, curr_pointer, :]
        else:
            # If pointer exceeds seq_len, take the last valid action
            pred_actions = pred_actions[:, -1, :]
            
        pred_action = pred_actions.detach().cpu().numpy()
        action = (
            self.scalers["action_scaler"]
            .inverse_transform(pred_action)
        )

        return action.squeeze(-1)
    
    def on_fit_start(self) -> None:
        self.scalers = self.trainer.datamodule.scalers
        self.state_universe.attach_scaler(self.scalers["state_scaler"])

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        if self.scalers is None:
            raise ValueError("Scalers missing: fit or assign scalers before training to enable checkpoint saving.")
        checkpoint["scalers"] = self.scalers
        checkpoint["state_processor_meta"] = self.state_universe.get_metadata()
    
    def on_load_checkpoint(self, checkpoint: dict) -> None:
        self.scalers = checkpoint["scalers"]
        meta = checkpoint.get("state_processor_meta")
        if meta is not None:
            self.state_universe = StateUniverse.from_metadata(meta)
        self.state_universe.attach_scaler(self.scalers["state_scaler"])


class DTBiddingAgent(BaseBiddingAgent):
    def __init__(
        self,
        adv_indicies: list[int] | np.ndarray,
        budget: list[float] | np.ndarray,
        cpa: list[float] | np.ndarray,
        category: list[int] | np.ndarray,
        name: str = "DT",
        model_dir: str | Path | None = None,
        checkpoint_file: str = "best.ckpt",
        model: DTModel | None = None,
        target_rtg: float = 2.0,
    ) -> None:
        super().__init__(adv_indicies, budget, cpa, category, name)

        if not ((model_dir is None) ^ (model is None)):
            raise ValueError("Provide exactly one of model_dir or model.")
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if model is not None:
            self.model = model
        else:
            self.model = DTModel.load_from_checkpoint(
                Path(model_dir) / checkpoint_file,
                map_location=device,
                weights_only=False,
            )
        self.model.eval()
        
        self.target_rtg = target_rtg
        
    def reset_buffers(self) -> None:
        """Reset sequence buffers for decision transformer inference."""
        batch_size = self.num_advertisers
        seq_len = self.model.hparams.seq_len
        state_dim = self.model.state_universe.state_dim
        action_dim = self.model.hparams.action_dim

        # Use DTInferenceBuffer instead of manual numpy ring buffers
        self.buffer = DTInferenceBuffer(
            B=batch_size,
            L=seq_len,
            state_dim=state_dim,
            action_dim=action_dim,
            dtype=np.float32,
        )

        # Track last predicted action for teacher forcing
        self.last_action = np.zeros((batch_size, action_dim), dtype=np.float32)

    def reset(self, budget=None, cpa=None, budget_ratio=None, cpa_ratio=None) -> None:
        super().reset(
            budget=budget, 
            cpa=cpa, 
            budget_ratio=budget_ratio, 
            cpa_ratio=cpa_ratio,
        )
        
        self.reset_buffers()

    def bidding(self, timeStepIndex: int, pValues: np.ndarray, pValueSigmas: np.ndarray, auction_history) -> np.ndarray:
        states = extract_state_features(
            adv_indices=self.adv_indicies,
            timeStepIndex=timeStepIndex,
            budget=self.budget,
            remaining_budget=self.remaining_budget,
            auction_history=auction_history,
            pValues=pValues,
            state_universe=self.model.state_universe,
            total_ticks=NUM_TICKS,
        )

        if timeStepIndex > 0:
            reward_type = self.model.hparams.reward_type  # "sparse" or "dense"
            penalties, reward_step = auction_history.compute_cpa_penalty_series(
                adv_indices=self.adv_indicies,
                penalty_power=2.0,  # TODO: hard-coded for now
                reward_type=reward_type,
            )
            # Score-to-go: target - S_{t-1}  where  S_{t-1} = P_{t-1} * R_{t-1}
            running_penalty = penalties[-1]              # last step's running CPA penalty, shape (A,)
            cum_reward = reward_step.sum(axis=0)         # cumulative reward so far, shape (A,)
            current_rtg = self.target_rtg - (running_penalty * cum_reward) / self.model.hparams.rtg_scale
        else:
            current_rtg = np.full((self.num_advertisers,), self.target_rtg, dtype=np.float32)

        # Append this step to the inference buffer; only provide action_prev when t > 0
        self.buffer.append(
            state_t=states,
            rtg_t=current_rtg,
            t_t=timeStepIndex,
            action_prev=self.last_action if timeStepIndex > 0 else None,
        )

        # Pack into fixed-length arrays
        seq_states, seq_actions, seq_rtgs, seq_timesteps, seq_mask = self.buffer.pack()
        curr_pointer = min(len(self.buffer) - 1, self.model.hparams.seq_len - 1)

        # Use model's predict for normalization and inference
        alpha = self.model.predict(
            states=seq_states,
            actions=seq_actions,
            rtgs=seq_rtgs,
            time_steps=seq_timesteps,
            mask=seq_mask,
            curr_pointer=curr_pointer,
        )

        assert alpha.ndim == 1, f"Expected alpha to be 1D, got {alpha.ndim}D."
        # Store the current action prediction
        self.last_action[:] = alpha[:, None]

        return alpha[None, :].clip(min=0.0)
