from pathlib import Path
from typing import Any, TYPE_CHECKING

import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from rlbidder.agents.base import BaseBiddingAgent
from rlbidder.agents.logging_mixin import TrainingLogMixin
from rlbidder.constants import NUM_TICKS
from rlbidder.models.networks import init_trunc_normal
from rlbidder.models.utils import extract_state_features
from rlbidder.state_universe.universe import StateUniverse
from rlbidder.state_universe.specs import get_state_spec

if TYPE_CHECKING:
    from rlbidder.state_universe.specs import StateSpec


class Actor(nn.Module):
    def __init__(
        self,
        state_dim: int,
        hidden_sizes: list[int] = [512, 512, 512],
    ) -> None:
        super(Actor, self).__init__()

        all_sizes = [state_dim] + hidden_sizes
        layers = []
        # Build the network layers
        for in_features, out_features in zip(all_sizes[:-1], all_sizes[1:]):
            layers += [
                nn.Linear(in_features, out_features),
                nn.ReLU()
            ]
        # Add final output layer
        layers += [
            nn.Linear(all_sizes[-1], 1),
            # nn.Tanh(),
        ]

        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class BCModel(TrainingLogMixin, L.LightningModule):
    def __init__(
        self,
        state_dim: int | None = None,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        hidden_sizes: list[int] = [512, 512, 512],
        val_metric: str = "mean_score",
        state_spec_name: str = "auctionnet_16",
        state_spec: "StateSpec | None" = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["state_spec"])

        spec = state_spec if state_spec is not None else get_state_spec(state_spec_name)
        self.state_universe = StateUniverse(spec)
        active_dim = state_dim if state_dim is not None else self.state_universe.active_dim

        self.actor = Actor(active_dim, hidden_sizes=hidden_sizes)
        self.actor.apply(lambda m: init_trunc_normal(m, std=1e-2))

        self.scalers = None

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.actor(states)

    def configure_optimizers(self) -> optim.Optimizer:
        return optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
            fused=True,
        )

    def training_step(self, batch: tuple[torch.Tensor, ...], batch_idx: int) -> torch.Tensor:
        states, actions, rewards, next_states, dones, cpa_compliance_ratios, pacing_compliance_ratios, time_step_indices = batch

        states = self.state_universe.process_training(states)
        preds = self(states)
        loss = F.mse_loss(preds, actions)
        
        # lightweight logs
        log_args = dict(on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log_dict(
            {
                "train/loss": loss,
                "train/target_actions/mean": actions.mean(),
                "train/pred_actions/mean": preds.mean(),
            },
            **log_args,
        )
        if self._should_log_heavy():
            with torch.no_grad():
                self.log_raw_action_stats(
                    actions.detach().float().cpu().numpy(),
                    preds.detach().float().cpu().numpy(),
                    log_args,
                )

        return loss
    
    def validation_step(self, batch: Any, batch_idx: int) -> None:
        # No-op: ensure validation loop runs so on_validation_epoch_end is called
        return None

    def on_validation_epoch_end(self) -> None:
        self.log_validation_metrics(BCBiddingAgent, "BC", {"model": self})
    
    @torch.inference_mode()
    def predict(self, state: np.ndarray) -> np.ndarray:
        if self.training:
            raise RuntimeError("Cannot call predict in training mode. Use model.eval() before inference.")
        
        if state.ndim != 2:
            raise ValueError(f"Expected state to be 2D, got {state.ndim}D.")
        
        features = self.state_universe.process_inference(state, device=self.device)
        action = self.actor(features).detach().cpu().numpy()
        action = self.scalers["action_scaler"].inverse_transform(action)
        
        return action.squeeze(1)
    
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


class BCBiddingAgent(BaseBiddingAgent):
    """Behavioral Cloning (BC) Agent."""

    def __init__(
        self,
        adv_indicies: list[int] | np.ndarray,
        budget: list[float] | np.ndarray,
        cpa: list[float] | np.ndarray,
        category: list[int] | np.ndarray,
        name: str = "BC",
        model_dir: str | Path | None = None,
        checkpoint_file: str = "best.ckpt",
        model: BCModel | None = None,
    ) -> None:
        super().__init__(adv_indicies, budget, cpa, category, name)

        if not ((model_dir is None) ^ (model is None)):
            raise ValueError("Provide exactly one of model_dir or model.")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if model is not None:
            self.model = model
        else:
            self.model = BCModel.load_from_checkpoint(
                Path(model_dir) / checkpoint_file,
                map_location=device,
                weights_only=False,
            )
        self.model.eval()

    def reset(self, budget=None, cpa=None, budget_ratio=None, cpa_ratio=None) -> None:
        super().reset(
            budget=budget, 
            cpa=cpa, 
            budget_ratio=budget_ratio, 
            cpa_ratio=cpa_ratio,
        )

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
        
        alpha = self.model.predict(states)
        return alpha[None, :].clip(min=0.0)
