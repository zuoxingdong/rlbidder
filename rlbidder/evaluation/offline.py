"""Offline (log-based) campaign evaluation for AuctionNet-style data.

Unlike the online evaluator which runs a full multi-agent auction simulator,
the offline evaluator replays historical auction outcomes: the market price
(``leastWinningCost``) comes from the logged data, not from competing agents.
A single agent competes against the historical market.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import lightning as L
import numpy as np
import polars as pl
from tqdm import tqdm

from rlbidder.constants import DEFAULT_SEED, MIN_REMAINING_BUDGET
from rlbidder.envs.sampler import sample_pValues_and_conversions_scipy
from rlbidder.evaluation.history import StepwiseAuctionHistory, compute_terminal_pacing_penalty
from rlbidder.evaluation.online import load_delivery_period_auction_data
from rlbidder.evaluation.utils import compute_action_jump_metrics, evaluate_score_with_constraint_penalty
from rlbidder.utils import generate_seeds

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

def load_offline_delivery_period_data(
    data_dir: Path,
    period: int,
    verbose: bool = True,
) -> dict[str, Any]:
    """Load eval-period parquet and extract per-tick arrays for offline replay.

    In addition to pValues / pValueSigmas (loaded by the shared helper),
    this function also extracts the historical ``leastWinningCost`` per
    (timestep, advertiser, impression) as the market price for offline
    auction replay.
    """
    base_data = load_delivery_period_auction_data(data_dir, period, verbose=verbose)

    lf = base_data["lf"]

    logger.debug("Aggregating leastWinningCost for each timestep...")
    df_lwc = (
        lf
        .group_by("timeStepIndex")
        .agg(pl.col("leastWinningCost").sort_by("advertiserNumber"))
        .sort("timeStepIndex")
        .collect()
    )
    leastWinningCosts = [
        np.asarray(list(p), dtype=float).T
        for p in df_lwc.get_column("leastWinningCost")
    ]

    base_data["leastWinningCosts"] = leastWinningCosts
    return base_data


# ---------------------------------------------------------------------------
# Budget enforcement
# ---------------------------------------------------------------------------

def _handle_overbudget(
    bids: np.ndarray,
    win_status: np.ndarray,
    cost: np.ndarray,
    remaining_budget: np.ndarray,
    adv_indices: np.ndarray,
) -> None:
    """Zero out the most expensive wins until cost fits within remaining budget.

    Modifies *bids*, *win_status*, and *cost* in-place.
    """
    for adv_idx in np.atleast_1d(np.asarray(adv_indices, dtype=int)):
        total = float(cost[:, adv_idx].sum())
        excess = total - float(remaining_budget[adv_idx])
        if excess <= 0.0:
            continue
        win_rows = np.nonzero(win_status[:, adv_idx])[0]
        if win_rows.size == 0:
            continue
        win_costs = cost[win_rows, adv_idx]
        order = np.argsort(win_costs)[::-1]
        cum = win_costs[order].cumsum()
        m = int(np.searchsorted(cum, excess, side="left") + 1)
        drop = win_rows[order[:m]]
        bids[drop, adv_idx] = 0.0
        win_status[drop, adv_idx] = False
        cost[drop, adv_idx] = 0.0


# ---------------------------------------------------------------------------
# Single-timestep offline replay
# ---------------------------------------------------------------------------

def _run_offline_timestep(
    agent: Any,
    tick: int,
    p_values: np.ndarray,
    p_value_sigmas: np.ndarray,
    least_winning_costs: np.ndarray,
    sampled_conversions: np.ndarray,
    min_remaining_budget: float,
    auction_history: StepwiseAuctionHistory,
) -> None:
    """Run one offline timestep: bid, compare to market price, enforce budget."""
    low_budget = agent.remaining_budget < min_remaining_budget

    if np.all(low_budget):
        prev = auction_history.avg_alphas[max(auction_history.steps_added - 1, 0)]
        alpha = np.broadcast_to(prev[np.newaxis, :], p_values.shape).copy()
    else:
        alpha = agent.bidding(
            timeStepIndex=tick,
            pValues=p_values[:, agent.adv_indicies],
            pValueSigmas=p_value_sigmas[:, agent.adv_indicies],
            auction_history=auction_history,
        )
        # Expand agent-local alpha to full advertiser space
        full_alpha = np.zeros_like(p_values, dtype=float)
        full_alpha[:, agent.adv_indicies] = alpha
        alpha = full_alpha

        if np.any(low_budget):
            prev = auction_history.avg_alphas[max(auction_history.steps_added - 1, 0)]
            for local_i, global_i in enumerate(agent.adv_indicies):
                if low_budget[local_i]:
                    alpha[:, global_i] = prev[global_i]

    bids = alpha * p_values

    # Zero bids for exhausted advertisers
    if np.any(low_budget):
        for local_i, global_i in enumerate(agent.adv_indicies):
            if low_budget[local_i]:
                bids[:, global_i] = 0.0

    # Offline auction: win if bid >= historical market price (second-price model)
    win_status = (bids >= least_winning_costs) & (bids > 1e-12)
    if np.any(low_budget):
        for local_i, global_i in enumerate(agent.adv_indicies):
            if low_budget[local_i]:
                win_status[:, global_i] = False

    # Cost = market price for winners (second-price semantics)
    cost = np.where(win_status, least_winning_costs, 0.0)

    _handle_overbudget(
        bids=bids,
        win_status=win_status,
        cost=cost,
        remaining_budget=agent.remaining_budget,
        adv_indices=agent.adv_indicies,
    )

    conversions = win_status * sampled_conversions

    total_cost = cost.sum(axis=0)
    agent.spend(total_cost)

    auction_history.push(
        pValues=p_values,
        bids=bids,
        least_winning_costs=least_winning_costs,
        win_status=win_status,
        costs=cost,
        conversions=conversions,
        alphas=alpha,
    )


# ---------------------------------------------------------------------------
# Full campaign simulation
# ---------------------------------------------------------------------------

def simulate_offline_campaign(
    agent: Any,
    period: int,
    num_advertisers: int,
    num_timesteps: int,
    pValues: list[np.ndarray],
    pValueSigmas: list[np.ndarray],
    leastWinningCosts: list[np.ndarray],
    sampled_conversions: list[np.ndarray] | None = None,
    budget_ratio: float = 1.0,
    cpa_ratio: float = 1.0,
    min_remaining_budget: float = MIN_REMAINING_BUDGET,
    verbose: bool = True,
    seed: int = DEFAULT_SEED,
) -> tuple[pl.DataFrame, pl.DataFrame, StepwiseAuctionHistory]:
    """Simulate a full offline campaign using historical market prices.

    A single agent bids against recorded ``leastWinningCost`` for each
    impression.  Wins when ``bid >= leastWinningCost``, pays the market price
    (second-price semantics).  Budget is enforced per-tick by dropping the
    most expensive wins first.
    """
    L.seed_everything(seed, verbose=verbose)

    auction_history = StepwiseAuctionHistory(
        num_steps=num_timesteps,
        num_advertisers=num_advertisers,
    )
    auction_history.set_agent_meta_info([agent])

    agent.reset(budget_ratio=budget_ratio, cpa_ratio=cpa_ratio)

    # Track first tick each advertiser exhausts its budget
    n_advs = len(agent.adv_indicies)
    exhaust_tick = np.full(n_advs, -1, dtype=int)

    pbar = tqdm(
        range(num_timesteps),
        desc=f"[Offline] Period {period}",
        disable=not verbose,
    )
    for t in pbar:
        _run_offline_timestep(
            agent=agent,
            tick=t,
            p_values=pValues[t],
            p_value_sigmas=pValueSigmas[t],
            least_winning_costs=leastWinningCosts[t],
            sampled_conversions=sampled_conversions[t] if sampled_conversions is not None else np.ones_like(pValues[t]),
            min_remaining_budget=min_remaining_budget,
            auction_history=auction_history,
        )

        newly_exhausted = (exhaust_tick < 0) & (agent.remaining_budget < min_remaining_budget)
        exhaust_tick[newly_exhausted] = t

    # ----- Aggregate results -----
    total_conversions = auction_history.get_total_conversions()
    realized_cpa = auction_history.compute_realized_cpa()
    cpa_constraints = np.zeros(num_advertisers)
    cpa_constraints[agent.adv_indicies] = agent.cpa

    scores = evaluate_score_with_constraint_penalty(
        value=total_conversions,
        estimated_constraint=realized_cpa,
        target_constraint=cpa_constraints,
        beta=2,
    )

    budget_spent_ratio = (agent.budget - agent.remaining_budget) / agent.budget
    timeleft_at_terminal = np.where(
        exhaust_tick >= 0,
        1.0 - exhaust_tick / max(num_timesteps - 1, 1),
        0.0,
    )
    pacing_penalties = compute_terminal_pacing_penalty(
        budget_spent_ratio=budget_spent_ratio,
        timeleft_at_terminal=timeleft_at_terminal,
    )
    pacing_scores = total_conversions[agent.adv_indicies] * pacing_penalties

    # Campaign-level summary
    df_campaign_report = pl.DataFrame({
        "period": [period],
        "rotate_index": [0],
        "num_agents": [1],
        "seed": [seed],
        "num_advertisers": [int(num_advertisers)],
        "num_timesteps": [int(num_timesteps)],
        "total_conversions_all": [float(np.nansum(total_conversions))],
        "mean_realized_cpa": [float(np.nanmean(realized_cpa))],
        "mean_cpa_constraint": [float(np.mean(cpa_constraints))],
        "total_conversions_per_advertiser": [total_conversions.tolist()],
        "realized_cpa_per_advertiser": [np.round(realized_cpa, 2).tolist()],
        "cpa_constraints_per_advertiser": [cpa_constraints.tolist()],
    })

    indices = agent.adv_indicies
    cpa_exceed_ratio = (
        (realized_cpa[indices] - cpa_constraints[indices])
        / (cpa_constraints[indices] + 1e-10)
    )
    action_jump_metrics = compute_action_jump_metrics(
        auction_history.avg_alphas[: len(auction_history)], indices,
    )

    df_agent_summary = pl.DataFrame([{
        "period": period,
        "rotate_index": 0,
        "seed": seed,
        "agent_name": agent.name,
        "advertiser_indices": indices.tolist(),
        "score_list": scores[indices].tolist(),
        "pacing_score_list": pacing_scores.tolist(),
        "pacing_penalty_list": pacing_penalties.tolist(),
        "conversion_list": total_conversions[indices].tolist(),
        "realized_cpa_list": realized_cpa[indices].tolist(),
        "cpa_constraint_list": cpa_constraints[indices].tolist(),
        "cpa_exceed_ratio_list": cpa_exceed_ratio.tolist(),
        "budget_spent_ratio_list": budget_spent_ratio.tolist(),
        **action_jump_metrics,
    }])

    return df_campaign_report, df_agent_summary, auction_history


# ---------------------------------------------------------------------------
# Evaluator class
# ---------------------------------------------------------------------------

class OfflineCampaignEvaluator:
    """Offline evaluator that replays historical auction data.

    Unlike :class:`OnlineCampaignEvaluator` which runs a full multi-agent
    auction simulator, this evaluator uses the logged ``leastWinningCost``
    as the market price.  A single agent competes against historical data.

    The interface is intentionally kept similar to ``OnlineCampaignEvaluator``
    so that evaluation scripts can switch between them with minimal changes.
    """

    def __init__(
        self,
        data_dir: Path,
        min_remaining_budget: float = MIN_REMAINING_BUDGET,
        delivery_period_indices: list[int] | None = None,
        seeds: list[int] | None = None,
        base_seed: int | None = None,
        num_seeds: int | None = None,
        cache_dir: Path | None = None,
        verbose: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.min_remaining_budget = min_remaining_budget
        self.verbose = verbose
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

        if delivery_period_indices is None:
            delivery_period_indices = (
                pl.scan_parquet(self.data_dir / "eval-period-*.parquet")
                .select("deliveryPeriodIndex")
                .unique()
                .sort("deliveryPeriodIndex")
                .collect()
                .get_column("deliveryPeriodIndex")
                .to_list()
            )
        self.delivery_period_indices = [int(p) for p in delivery_period_indices]

        if seeds is not None:
            self.seeds = seeds
        elif base_seed is not None and num_seeds is not None:
            self.seeds = generate_seeds(base_seed, num_seeds)
        else:
            self.seeds = [DEFAULT_SEED]

        # Load data per period
        self.eval_data: dict[int, dict[str, Any]] = {}
        for period in self.delivery_period_indices:
            logger.info("Loading offline auction data for period %s...", period)
            data = load_offline_delivery_period_data(
                self.data_dir, period, verbose=self.verbose,
            )

            cache_root = self.cache_dir or self.data_dir
            presampled_conversions: dict[int, list[np.ndarray]] = {}
            for seed in self.seeds:
                cache_path = cache_root / f"presampled_conversions_period-{period}_seed-{seed}.joblib"
                if cache_path.exists():
                    logger.info("Loading presampled conversions from cache: %s", cache_path.name)
                    try:
                        presampled_conversions[seed] = joblib.load(cache_path)
                        continue
                    except Exception as exc:
                        logger.warning("Failed to load cache %s: %s", cache_path.name, exc)
                _, sampled_conversions = sample_pValues_and_conversions_scipy(
                    pValues=data["pValues"],
                    pValueSigmas=data["pValueSigmas"],
                    seed=seed,
                )
                presampled_conversions[seed] = sampled_conversions
                try:
                    joblib.dump(sampled_conversions, cache_path, compress=3)
                    logger.info("Saved presampled conversions to cache: %s", cache_path.name)
                except Exception as exc:
                    logger.warning("Failed to save cache: %s", exc)

            self.eval_data[period] = {
                "num_advertisers": data["num_advertisers"],
                "num_timesteps": data["num_timesteps"],
                "budget": data["budget"],
                "cpa": data["cpa"],
                "category": data["category"],
                "pValues": data["pValues"],
                "pValueSigmas": data["pValueSigmas"],
                "leastWinningCosts": data["leastWinningCosts"],
                "presampled_conversions": presampled_conversions,
            }
            logger.info(
                "Period %s loaded for offline eval: %s timesteps, %s advertisers",
                period, data["num_timesteps"], data["num_advertisers"],
            )

    def evaluate(
        self,
        control_agent_configs: tuple,
        budget_ratio: float | None = None,
        cpa_ratio: float | None = None,
        **kwargs: Any,
    ) -> tuple[pl.DataFrame, pl.DataFrame, list[StepwiseAuctionHistory], Any]:
        """Evaluate a single agent across all periods and seeds.

        Args:
            control_agent_configs: ``(AgentClass, name, agent_kws, campaign_cfg)``
            budget_ratio: Ratio to scale budgets.
            cpa_ratio: Ratio to scale CPA constraints.

        Returns:
            Same 4-tuple as ``OnlineCampaignEvaluator.evaluate``:
            ``(df_campaign_reports, df_agent_summaries, auction_histories, last_agent)``
        """
        campaign_reports: list[pl.DataFrame] = []
        agent_summaries: list[pl.DataFrame] = []
        auction_histories: list[StepwiseAuctionHistory] = []
        last_agent = None

        AgentClass, name, agent_kws, campaign_cfg = control_agent_configs

        for period in self.delivery_period_indices:
            data = self.eval_data[period]
            pbar = tqdm(
                self.seeds,
                desc=f"[Offline] Period {period}",
                disable=not self.verbose,
            )
            for seed in pbar:
                agent = AgentClass(
                    name=name,
                    adv_indicies=np.arange(data["num_advertisers"]),
                    budget=data["budget"],
                    cpa=data["cpa"],
                    category=data["category"],
                    **agent_kws,
                    **campaign_cfg,
                )

                df_cr, df_as, ah = simulate_offline_campaign(
                    agent=agent,
                    period=period,
                    num_advertisers=data["num_advertisers"],
                    num_timesteps=data["num_timesteps"],
                    pValues=data["pValues"],
                    pValueSigmas=data["pValueSigmas"],
                    leastWinningCosts=data["leastWinningCosts"],
                    sampled_conversions=data["presampled_conversions"][seed],
                    budget_ratio=budget_ratio if budget_ratio is not None else 1.0,
                    cpa_ratio=cpa_ratio if cpa_ratio is not None else 1.0,
                    min_remaining_budget=self.min_remaining_budget,
                    verbose=False,
                    seed=seed,
                )
                campaign_reports.append(df_cr)
                agent_summaries.append(df_as)
                auction_histories.append(ah)
                last_agent = agent

        df_campaign_reports = pl.concat(campaign_reports) if campaign_reports else pl.DataFrame()
        df_agent_summaries = pl.concat(agent_summaries) if agent_summaries else pl.DataFrame()

        return df_campaign_reports, df_agent_summaries, auction_histories, last_agent
