"""FTRL-style budget pacing agent based on dual online mirror descent.

Reference: https://arxiv.org/abs/2202.12472
"""

import numpy as np

from rlbidder.agents.base import BaseBiddingAgent
from rlbidder.constants import NUM_TICKS
from rlbidder.evaluation.history import StepwiseAuctionHistory


class FTRLBiddingAgent(BaseBiddingAgent):
    """FTRL-style budget pacing agent based on dual online mirror descent.

    Maintains a per-advertiser dual variable lambda and returns
    alpha = 1 / lambda as the bid multiplier (bid = alpha * pValue).

    Uses the multiplicative update from Theorem 1 (Gao et al., 2022):
        lambda_new = lambda * exp(eta * (R - 1))
    where R = actual_spend / target_spend.

    Reference: https://arxiv.org/abs/2202.12472
    """

    def __init__(
        self,
        adv_indicies: list[int] | np.ndarray,
        budget: list[float] | np.ndarray,
        cpa: list[float] | np.ndarray,
        category: list[int] | np.ndarray,
        expected_spend_ratio: np.ndarray | list[float] | None = None,
        name: str = "FTRL",
        eta: float = 0.1,
    ) -> None:
        super().__init__(adv_indicies, budget, cpa, category, name)

        num_batched_agents = len(self.adv_indicies)

        if expected_spend_ratio is None:
            ratio = np.ones((NUM_TICKS, num_batched_agents), dtype=float)
        else:
            arr = np.array(expected_spend_ratio, dtype=float)
            if arr.ndim == 1:
                if arr.shape[0] != NUM_TICKS:
                    raise ValueError(
                        f"expected_spend_ratio length must be {NUM_TICKS}, got {arr.shape[0]}"
                    )
                ratio = np.tile(arr[:, None], (1, num_batched_agents))
            elif arr.shape == (NUM_TICKS, num_batched_agents):
                ratio = arr
            else:
                raise ValueError(
                    f"expected_spend_ratio must be shape ({NUM_TICKS}, {num_batched_agents}) "
                    f"or ({NUM_TICKS},), got {arr.shape}"
                )

        col_sums = ratio.sum(axis=0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            normalized = np.divide(
                ratio, col_sums,
                out=np.full_like(ratio, 1.0 / NUM_TICKS, dtype=float),
                where=(col_sums > 0),
            )
        self.expected_spend_ratio = normalized
        self.eta = float(eta)
        self._lambda: np.ndarray | None = None

    def reset(
        self,
        budget: list[float] | np.ndarray | None = None,
        cpa: list[float] | np.ndarray | None = None,
        budget_ratio: float | None = None,
        cpa_ratio: float | None = None,
    ) -> None:
        super().reset(budget=budget, cpa=cpa, budget_ratio=budget_ratio, cpa_ratio=cpa_ratio)
        self._lambda = None

    def bidding(
        self,
        timeStepIndex: int,
        pValues: np.ndarray,
        pValueSigmas: np.ndarray,
        auction_history: StepwiseAuctionHistory,
    ) -> np.ndarray:
        if self._lambda is None:
            init_alpha = np.maximum(self.cpa.astype(float), 1e-6)
            self._lambda = 1.0 / init_alpha
        else:
            actual_cost = auction_history.sum_costs[timeStepIndex - 1, self.adv_indicies]
            ratio_remaining = self.expected_spend_ratio[timeStepIndex:, :].sum(axis=0)
            ratio_prev = self.expected_spend_ratio[timeStepIndex - 1, :]
            remaining_ticks = max(1, NUM_TICKS - timeStepIndex)
            with np.errstate(divide="ignore", invalid="ignore"):
                target_spend = np.where(
                    ratio_remaining > 0,
                    self.remaining_budget * (ratio_prev / ratio_remaining),
                    self.remaining_budget / remaining_ticks,
                )
            target_spend = np.maximum(target_spend, 1e-10)
            R = actual_cost / target_spend
            log_step = np.clip(self.eta * (R - 1.0), -10.0, 10.0)
            self._lambda = self._lambda * np.exp(log_step)

        alpha = 1.0 / self._lambda
        return alpha[None, :] * pValues
