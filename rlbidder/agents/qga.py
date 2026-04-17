"""QGA: Q-Regularized DT Agent for Auto-Bidding.

Decision Transformer augmented with Q-value regularization (IQL-style).

Training adds two components on top of DTModel:
  - EnsembledQNetwork (distributional HLGauss) + ValueNetwork trained with IQL TD
  - Q-reg term: -Q(s, pi(s)) added to the actor loss

Gradient flow of Q-reg:  Q(s, pi_actions) → ∂Q/∂a * ∂pi/∂θ_DT
The Q/V networks are training-only; inference is identical to DTBiddingAgent.
"""

from __future__ import annotations

import copy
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
from rlbidder.models.networks import (
    EnsembledQNetwork,
    LearnableScalar,
    NormalHead,
    ValueNetwork,
    init_trunc_normal,
    polyak_update,
)
from rlbidder.models.optim import (
    LinearWarmupConstantCosineAnnealingLR,
    clip_grad_norm_fast,
    fix_global_step_for_multi_optimizers,
    get_decay_and_no_decay_params,
)
from rlbidder.models.transformers import DecisionTransformer, DTInferenceBuffer
from rlbidder.models.utils import extract_state_features, masked_mean
from rlbidder.state_universe.specs import get_state_spec
from rlbidder.state_universe.universe import StateUniverse


class QGAModel(TrainingLogMixin, L.LightningModule):
    def __init__(
        self,
        # ---- DT hyperparams (identical to DTModel) ----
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
        rtg_scale: float = 46.0,
        target_rtg: float = 2.0,
        target_entropy: float | None = -0.5,
        alpha_init_value: float = 0.5,
        use_lr_scheduler: bool = True,
        lr_warmup_steps: int = 50_000,
        lr_constant_steps: int = 300_000,
        lr_min: float = 1e-8,
        actor_grad_clip_norm: float = 10.0,
        mean_l2_coeff: float = 0.00001,
        std_l2_coeff: float = 0.0001,
        std_softplus_bias: float = 1.38,
        bc_alpha: float = 0.1,
        val_metric: str = "mean_score",
        state_spec_name: str = "auctionnet_16",
        reward_type: str = "dense",
        # ---- Q-regularization hyperparams (new vs DTModel) ----
        q_reg_coeff: float = 1.0,
        gamma: float = 0.99,
        tau: float = 0.005,
        num_q_models: int = 2,
        q_hidden_sizes: list[int] = [256, 256, 256],
        hlg_q_num_atoms: int = 101,
        hlg_q_vmin: float = 0.0,
        hlg_q_vmax: float = 20.0,
        hlg_q_sigma_to_bin_width_ratio: float = 0.75,
        hlg_q_prior_scale: float = 40.9,
        enable_q_normalization: bool = True,
        expectile_tau: float = 0.8,
        lr_critic: float = 3e-4,
        lr_value: float = 3e-4,
        critic_grad_clip_norm: float = 1.0,
        value_grad_clip_norm: float = 1.0,
        reweight_w: float = 0.005,
        reward_scale: float = 1.0,
        reward_bias: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters()

        spec = get_state_spec(state_spec_name)
        self.state_universe = StateUniverse(spec)
        active_dim = state_dim if state_dim is not None else self.state_universe.active_dim

        # ---- DT backbone (identical to DTModel) ----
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

        self.alpha = LearnableScalar(
            init_value=math.log(alpha_init_value),
            log_space=True,
            min_log_value=math.log(1e-6),
            max_log_value=math.log(1e9),
        )

        # ---- Q / Value networks (IQL-style, new vs DTModel) ----
        self.qf = EnsembledQNetwork(
            state_dim=active_dim,
            action_dim=action_dim,
            num_models=num_q_models,
            hidden_sizes=q_hidden_sizes,
            output_dim=hlg_q_num_atoms,
            layer_norm=True,
            vmin=hlg_q_vmin,
            vmax=hlg_q_vmax,
            sigma_to_bin_width_ratio=hlg_q_sigma_to_bin_width_ratio,
            prior_scale=hlg_q_prior_scale,
        )
        self.target_qf = copy.deepcopy(self.qf)
        self.target_qf.eval()
        for p in self.target_qf.parameters():
            p.requires_grad_(False)

        self.vf = ValueNetwork(
            state_dim=active_dim,
            hidden_sizes=q_hidden_sizes,
            layer_norm=True,
        )

        self.scalers = None
        self.automatic_optimization = False

    def configure_optimizers(self):
        decay_params, no_decay_params = get_decay_and_no_decay_params(self.model, self.action_head)
        opt_dt = optim.AdamW(
            [
                {"params": decay_params, "weight_decay": self.hparams.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=self.hparams.lr,
            betas=(0.9, 0.995),
            weight_decay=0.0,
            fused=True,
        )
        opt_alpha = optim.AdamW(
            self.alpha.parameters(),
            lr=self.hparams.lr,
            betas=(0.9, 0.999),
            weight_decay=0.0,
            fused=True,
        )
        opt_qf = optim.AdamW(
            self.qf.parameters(),
            lr=self.hparams.lr_critic,
            betas=(0.9, 0.95),
            weight_decay=0.0,
            fused=True,
        )
        opt_vf = optim.AdamW(
            self.vf.parameters(),
            lr=self.hparams.lr_value,
            betas=(0.9, 0.95),
            weight_decay=0.0,
            fused=True,
        )

        if not self.hparams.use_lr_scheduler:
            return (
                {"optimizer": opt_dt},
                {"optimizer": opt_alpha},
                {"optimizer": opt_qf},
                {"optimizer": opt_vf},
            )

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
            {"optimizer": opt_qf},
            {"optimizer": opt_vf},
        )

    def training_step(self, batch: tuple[torch.Tensor, ...], batch_idx: int) -> None:
        opt_dt, opt_alpha, opt_qf, opt_vf = self.optimizers()
        sch_dt = self.lr_schedulers() if self.hparams.use_lr_scheduler else None
        fix_global_step_for_multi_optimizers(self.trainer, opt_alpha, opt_qf, opt_vf)

        states, actions, rewards, costs, dones, rtgs, time_steps, mask = batch
        states = self.state_universe.process_training(states)

        B, K, D = states.shape
        action_dim = actions.shape[-1]

        # Additive per-step ROI bonus: r̃_t = r_t + w · clip(r_t / (cost_t/budget), 0, 1)
        cpa_term = (rewards / (costs + 1e-8)).clamp(0.0, 1.0)
        penalized_rewards = rewards + self.hparams.reweight_w * cpa_term
        # Scale rewards
        penalized_rewards = penalized_rewards * self.hparams.reward_scale + self.hparams.reward_bias

        # ------------------------------------------------------------------ #
        # Derive per-step transitions from the sequence batch.                #
        # states[:, k] → states[:, k+1] are consecutive within each window.  #
        # Require both s_t and s_{t+1} to be valid (non-padded).             #
        # ------------------------------------------------------------------ #
        mask_t = mask[:, :-1].bool() & mask[:, 1:].bool()   # (B, K-1)
        flat = mask_t.reshape(-1)
        s_t    = states[:, :-1].reshape(-1, D)[flat]
        a_t    = actions[:, :-1].reshape(-1, action_dim)[flat]
        r_t    = penalized_rewards[:, :-1].reshape(-1)[flat]
        s_t1   = states[:, 1:].reshape(-1, D)[flat]
        done_t = dones[:, :-1].reshape(-1)[flat].float()

        # ------------------------------------------------------------------ #
        # Pass 1 — Value network (IQL expectile regression)                   #
        # V(s) is pushed toward the upper expectile of Q(s, a_dataset)        #
        # ------------------------------------------------------------------ #
        with torch.no_grad():
            q_tgt = (
                self.target_qf(s_t, a_t)[1].squeeze(-1)         # (num_models, N)
                .topk(k=2, dim=0, largest=False).values.mean(0) # conservative min-2, (N,)
                .detach()
            )
        v_t = self.vf(s_t).squeeze(-1)
        diff = q_tgt - v_t
        w = torch.where(diff < 0, 1.0 - self.hparams.expectile_tau, self.hparams.expectile_tau)
        value_loss = (w * diff.square()).mean()

        for opt in self.optimizers():
            opt.zero_grad(set_to_none=True)
        self.manual_backward(value_loss)
        vf_grad = clip_grad_norm_fast(
            self.vf.parameters(), max_norm=self.hparams.value_grad_clip_norm, foreach=True
        )
        opt_vf.step()

        # ------------------------------------------------------------------ #
        # Pass 2 — Q-network (TD with V(s') bootstrap)                        #
        # Using V(s') avoids querying the actor for next actions — the IQL    #
        # trick that makes offline TD training stable.                         #
        # ------------------------------------------------------------------ #
        with torch.no_grad():
            next_v = self.vf(s_t1).squeeze(-1)
            td_target = r_t + (1.0 - done_t) * self.hparams.gamma * next_v

        q_logits, qs = self.qf(s_t, a_t)
        critic_loss = self.qf.hlg_loss(
            q_logits,
            td_target[..., None].expand_as(qs).detach(),
            reduction="mean",
        )

        for opt in self.optimizers():
            opt.zero_grad(set_to_none=True)
        self.manual_backward(critic_loss)
        qf_grad = clip_grad_norm_fast(
            self.qf.parameters(), max_norm=self.hparams.critic_grad_clip_norm, foreach=True
        )
        opt_qf.step()

        # ------------------------------------------------------------------ #
        # Pass 3 — DT actor (BC + entropy + Q-reg)                            #
        #                                                                      #
        # Q-reg gradient flow:                                                 #
        #   actor_total_loss → q_reg_loss = -Q(s, pi_actions)                 #
        #   → ∂Q/∂pi_actions → ∂pi_actions/∂θ_DT                             #
        # Q-network weights receive gradients here but opt_qf is not stepped. #
        # ------------------------------------------------------------------ #
        time_steps_masked = time_steps.masked_fill(~mask.bool(), 0)
        scaled_rtgs = rtgs / self.hparams.rtg_scale

        r_out, s_out, a_out = self.model(
            states=states,
            actions=actions,
            returns_to_go=scaled_rtgs[..., :-1],
            time_steps=time_steps_masked,
        )
        mean_act, std_act = self.action_head(s_out)
        dist = BiasedSoftplusNormal(loc=mean_act, scale=std_act, safe_bound_eps=1e-6)

        bc_logprob = dist.log_prob(actions).squeeze(-1)
        pi_actions, pi_logprobs = dist.rsample_and_log_prob()
        pi_logprobs = pi_logprobs.squeeze(-1)
        entropy = -pi_logprobs
        alpha, log_alpha = self.alpha(return_log=True)

        # BC + entropy (identical to DTModel)
        dt_loss = masked_mean(mask, -(self.hparams.bc_alpha * bc_logprob + alpha.detach() * entropy))

        # Q-reg: flatten sequence → per-step, score DT's sampled actions
        flat_actor = mask.reshape(-1).bool()
        s_actor = states.reshape(-1, D)[flat_actor]
        pi_flat = pi_actions.reshape(-1, action_dim)[flat_actor]
        q_actor = (
            self.qf(s_actor, pi_flat)[1].squeeze(-1)            # (num_models, N)
            .topk(k=2, dim=0, largest=False).values.mean(0)     # (N,)
        )
        if self.hparams.enable_q_normalization:
            q_actor = q_actor / (q_actor.abs().mean().detach() + 1e-6)
        q_reg_loss = -q_actor.mean()

        mean_l2_loss = self.hparams.mean_l2_coeff * masked_mean(mask, (mean_act ** 2).squeeze(-1))
        std_l2_loss  = self.hparams.std_l2_coeff  * masked_mean(mask, (std_act ** 2).squeeze(-1))

        alpha_loss = masked_mean(mask, alpha * (entropy - self.hparams.target_entropy).detach())

        actor_total_loss = (
            dt_loss
            + self.hparams.q_reg_coeff * q_reg_loss
            + mean_l2_loss
            + std_l2_loss
        )

        for opt in self.optimizers():
            opt.zero_grad(set_to_none=True)
        self.manual_backward(actor_total_loss + alpha_loss)
        dt_grad = clip_grad_norm_fast(
            self.model.parameters(),
            self.action_head.parameters(),
            max_norm=self.hparams.actor_grad_clip_norm,
            foreach=True,
        )
        opt_dt.step()
        opt_alpha.step()
        if sch_dt is not None:
            sch_dt.step()

        # Polyak update target Q-network
        polyak_update(self.qf.parameters(), self.target_qf.parameters(), self.hparams.tau)

        # ---- Logging ----
        with torch.no_grad():
            log_args = dict(on_step=True, on_epoch=False, prog_bar=True, logger=True)
            self.log_dict(
                {
                    "train/alpha": alpha.item(),
                    "train/alpha_loss": alpha_loss.item(),
                    "train/entropy": masked_mean(mask, entropy).item(),
                    "train/mu": masked_mean(mask, mean_act.squeeze(-1)).item(),
                    "train/std": masked_mean(mask, std_act.squeeze(-1)).item(),
                    "train/dt_loss": dt_loss.item(),
                    "train/q_reg_loss": q_reg_loss.item(),
                    "train/q_actor_mean": q_actor.mean().item(),
                    "train/value_loss": value_loss.item(),
                    "train/critic_loss": critic_loss.item(),
                    "train/mean_l2_loss": mean_l2_loss.item(),
                    "train/std_l2_loss": std_l2_loss.item(),
                    "train/bc_log_prob": masked_mean(mask, bc_logprob).item(),
                    "train/actor_grad_norm": dt_grad.item(),
                    "train/lr": float(opt_dt.param_groups[0]["lr"]),
                    "global_step": self.global_step,
                },
                **log_args,
            )

            if self._should_log_heavy():
                flat_np = mask.detach().cpu().numpy().reshape(-1).astype(bool)
                target_scaled = actions.detach().float().cpu().numpy().reshape(-1, action_dim)[flat_np]
                pred_scaled = pi_actions.detach().float().cpu().numpy().reshape(-1, action_dim)[flat_np]
                self.log_raw_action_stats(target_scaled, pred_scaled, log_args)

        return None

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        return None

    def on_validation_epoch_end(self) -> None:
        self.log_validation_metrics(
            QGABiddingAgent,
            "QGA",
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
        # Identical to DTModel.predict — Q/V networks not used at inference.
        if self.training:
            raise RuntimeError("Cannot call predict in training mode. Use model.eval() before inference.")

        states = self.state_universe.process_inference(states, device=self.device)

        batch_size, seq_len, action_dim = actions.shape
        actions = (
            self.scalers["action_scaler"]
            .transform(actions.reshape(-1, action_dim))
            .reshape(batch_size, seq_len, action_dim)
        )
        actions    = torch.as_tensor(actions,    dtype=torch.float32, device=self.device)
        rtgs       = torch.as_tensor(rtgs,       dtype=torch.float32, device=self.device)
        time_steps = torch.as_tensor(time_steps, dtype=torch.int64,   device=self.device)
        mask       = torch.as_tensor(mask,       dtype=torch.bool,    device=self.device)

        states  = states  * mask[..., None]
        actions = actions * mask[..., None]
        rtgs    = rtgs    * mask

        r_out, s_out, a_out = self.model(
            states=states,
            actions=actions,
            returns_to_go=rtgs,
            time_steps=time_steps,
        )
        mean, std = self.action_head(s_out)
        pred_actions = BiasedSoftplusNormal(loc=mean, scale=std, safe_bound_eps=1e-6).deterministic_sample

        if curr_pointer < self.hparams.seq_len:
            pred_actions = pred_actions[:, curr_pointer, :]
        else:
            pred_actions = pred_actions[:, -1, :]

        pred_action = pred_actions.detach().cpu().numpy()
        action = self.scalers["action_scaler"].inverse_transform(pred_action)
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


class QGABiddingAgent(BaseBiddingAgent):
    """Bidding agent backed by QGAModel.

    Inference is identical to DTBiddingAgent — Q/V networks are training-only.
    """

    def __init__(
        self,
        adv_indicies: list[int] | np.ndarray,
        budget: list[float] | np.ndarray,
        cpa: list[float] | np.ndarray,
        category: list[int] | np.ndarray,
        name: str = "QGA",
        model_dir: str | Path | None = None,
        checkpoint_file: str = "best.ckpt",
        model: QGAModel | None = None,
        target_rtg: float = 2.0,
    ) -> None:
        super().__init__(adv_indicies, budget, cpa, category, name)

        if not ((model_dir is None) ^ (model is None)):
            raise ValueError("Provide exactly one of model_dir or model.")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if model is not None:
            self.model = model
        else:
            self.model = QGAModel.load_from_checkpoint(
                Path(model_dir) / checkpoint_file,
                map_location=device,
                weights_only=False,
            )
        self.model.eval()
        self.target_rtg = target_rtg

    def reset_buffers(self) -> None:
        batch_size = self.num_advertisers
        seq_len    = self.model.hparams.seq_len
        state_dim  = self.model.state_universe.state_dim
        action_dim = self.model.hparams.action_dim

        self.buffer = DTInferenceBuffer(
            B=batch_size, L=seq_len, state_dim=state_dim, action_dim=action_dim, dtype=np.float32
        )
        self.last_action = np.zeros((batch_size, action_dim), dtype=np.float32)

    def reset(self, budget=None, cpa=None, budget_ratio=None, cpa_ratio=None) -> None:
        super().reset(budget=budget, cpa=cpa, budget_ratio=budget_ratio, cpa_ratio=cpa_ratio)
        self.reset_buffers()

    def bidding(
        self,
        timeStepIndex: int,
        pValues: np.ndarray,
        pValueSigmas: np.ndarray,
        auction_history,
    ) -> np.ndarray:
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
            reward_type = self.model.hparams.reward_type
            penalties, reward_step = auction_history.compute_cpa_penalty_series(
                adv_indices=self.adv_indicies,
                penalty_power=2.0,
                reward_type=reward_type,
            )
            # Score-to-go: target - S_{t-1}  where  S_{t-1} = P_{t-1} * R_{t-1}
            running_penalty = penalties[-1]              # last step's running CPA penalty, shape (A,)
            cum_reward = reward_step.sum(axis=0)         # cumulative reward so far, shape (A,)
            current_rtg = self.target_rtg - (running_penalty * cum_reward) / self.model.hparams.rtg_scale
        else:
            current_rtg = np.full((self.num_advertisers,), self.target_rtg, dtype=np.float32)

        self.buffer.append(
            state_t=states,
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

        assert alpha.ndim == 1, f"Expected alpha to be 1D, got {alpha.ndim}D."
        self.last_action[:] = alpha[:, None]
        return alpha[None, :].clip(min=0.0)
