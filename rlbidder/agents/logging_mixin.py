"""Shared logging helpers for all trainable bidding-agent LightningModules."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import torch

from rlbidder.agents.base import BaseBiddingAgent
from rlbidder.agents.get_baseline_agent_configs import get_baseline_agent_configs
from rlbidder.constants import DEFAULT_SEED
from rlbidder.evaluation import (
    OfflineCampaignEvaluator,
    OnlineCampaignEvaluator,
    summarize_agent_scores,
)
from rlbidder.utils import regression_report

VAL_METRIC_KEYS = (
    "mean_returns",
    "mean_score",
    "mean_budget_spent_ratio",
)


class TrainingLogMixin:
    """Mixin providing reusable logging methods for bidding-agent LightningModules.

    Expects the host class to be a ``lightning.LightningModule`` with:
    - ``self.scalers: dict[str, object] | None``
    - ``self._campaign_evaluator: OnlineCampaignEvaluator | None``
    """

    # ------------------------------------------------------------------
    # Heavy-log guard
    # ------------------------------------------------------------------
    def _should_log_heavy(self) -> bool:
        return (
            self.logger is not None
            and self.trainer.is_global_zero
            and (self.global_step % self.trainer.log_every_n_steps == 0)
            and (self.scalers is not None)
        )

    # ------------------------------------------------------------------
    # Campaign evaluator accessor
    # ------------------------------------------------------------------
    def _get_campaign_evaluator(
        self,
    ) -> OnlineCampaignEvaluator | OfflineCampaignEvaluator:
        evaluator = getattr(self, "_campaign_evaluator", None)
        if evaluator is not None:
            return evaluator
        datamodule = getattr(self.trainer, "datamodule", None)
        if datamodule is None or not hasattr(datamodule, "evaluator"):
            raise RuntimeError(
                f"Campaign evaluator not available; provide one via "
                f"{type(self).__name__} or datamodule."
            )
        evaluator = getattr(datamodule, "evaluator", None)
        if evaluator is None or not isinstance(
            evaluator, (OnlineCampaignEvaluator, OfflineCampaignEvaluator)
        ):
            raise TypeError(
                f"{type(self).__name__} requires an OnlineCampaignEvaluator or "
                "OfflineCampaignEvaluator; pass one during initialization or "
                "attach to datamodule.evaluator."
            )
        self._campaign_evaluator = evaluator  # type: ignore[assignment]
        return evaluator

    # ------------------------------------------------------------------
    # Validation evaluation + broadcast + log
    # ------------------------------------------------------------------
    def log_validation_metrics(
        self,
        agent_cls: type[BaseBiddingAgent],
        agent_name: str,
        agent_kwargs: dict[str, Any],
    ) -> None:
        """Run campaign evaluation on rank 0, broadcast, and log 6 standard metrics.

        Args:
            agent_cls: BiddingAgent subclass to instantiate for evaluation.
            agent_name: Name string used to filter the agent summary table.
            agent_kwargs: Extra keyword arguments forwarded to ``agent_cls``.
        """
        metric_values = [0.0] * len(VAL_METRIC_KEYS)
        mean_pacing_score = 0.0

        if self.trainer.is_global_zero:
            agent_config = (
                agent_cls,
                agent_name,
                agent_kwargs,
                {},
            )
            all_agent_configs = get_baseline_agent_configs(seed=DEFAULT_SEED)

            with torch.inference_mode():
                evaluator = self._get_campaign_evaluator()
                eval_kwargs: dict[str, Any] = {
                    "control_agent_configs": agent_config,
                    "budget_ratio": 1.0,
                    "cpa_ratio": 1.0,
                }
                if isinstance(evaluator, OnlineCampaignEvaluator):
                    eval_kwargs["all_agent_configs"] = all_agent_configs
                (
                    _df_campaign_reports,
                    df_agent_summaries,
                    _auction_histories,
                    _agents,
                ) = evaluator.evaluate(**eval_kwargs)
                df_val = summarize_agent_scores(
                    df_agent_summaries, use_best_advertiser=False
                ).filter(pl.col("agent_name") == agent_name)

                metric_values = [
                    float(df_val.select(k).item()) for k in VAL_METRIC_KEYS
                ]
                if "mean_pacing_score" in df_val.columns:
                    mean_pacing_score = float(df_val.select("mean_pacing_score").item())

        vals = torch.tensor(
            metric_values + [mean_pacing_score], dtype=torch.float32, device=self.device
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            vals = self.trainer.strategy.broadcast(vals, src=0)
        metric_values = [float(x) for x in vals[:-1].tolist()]
        mean_pacing_score = float(vals[-1].item())

        log_dict = {f"val/{k}": v for k, v in zip(VAL_METRIC_KEYS, metric_values)}
        log_dict["val/mean_pacing_score"] = mean_pacing_score
        self.log_dict(
            log_dict,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            logger=True,
        )

    # ------------------------------------------------------------------
    # Raw-action inverse-transform + regression report + mean/std logging
    # ------------------------------------------------------------------
    def log_raw_action_stats(
        self,
        target_scaled: np.ndarray,
        pred_scaled: np.ndarray,
        log_args: dict[str, Any],
        *,
        scaler_key: str = "action_scaler",
    ) -> None:
        """Inverse-transform scaled actions and log regression + summary stats.

        Args:
            target_scaled: Ground-truth actions in *scaled* space ``(N, 1)``.
            pred_scaled: Predicted actions in *scaled* space ``(N, 1)``.
            log_args: kwargs forwarded to ``self.log_dict`` (on_step, etc.).
            scaler_key: Key into ``self.scalers`` for the action scaler.
        """
        scaler = self.scalers[scaler_key]
        target_raw = scaler.inverse_transform(target_scaled)
        pred_raw = scaler.inverse_transform(pred_scaled)

        self.log_dict(
            regression_report(y_true=target_raw, y_pred=pred_raw, prefix="train/raw_action/"),
            **log_args,
        )
        self.log_dict(
            {
                "train/target_actions_raw/mean": float(target_raw.mean()),
                "train/target_actions_raw/std": float(target_raw.std()),
                "train/pred_actions_raw/mean": float(pred_raw.mean()),
                "train/pred_actions_raw/std": float(pred_raw.std()),
            },
            **log_args,
        )
