import numpy as np
import polars as pl

from rlbidder.agents.budget_pacer import BudgetPacerBiddingAgent

# Predefined budgets and CPA constraints that mirror the rotation used during benchmarking.
# 48 advertisers total (6 categories × 8 agents each),
# allowing us to expose heterogeneous budget/CPA regimes for each agent.
EVAL_BUDGETS = np.array([
    [2900, 4350, 3000, 2400, 4800, 2000, 2050, 3500],
    [4600, 2000, 2800, 2350, 2050, 2900, 4750, 3450],
    [2000, 3500, 2200, 2700, 3100, 2100, 4850, 4100],
    [2000, 4800, 3050, 4250, 2850, 2250, 2000, 3900],
    [2000, 3250, 4450, 3550, 2700, 2100, 4650, 2000],
    [3400, 2650, 2300, 4100, 4800, 4450, 2000, 2050],
])
EVAL_CPAS = np.array([
    [100, 70, 90, 110, 60, 130, 120, 80],
    [70, 130, 100, 110, 120, 90, 60, 80],
    [130, 80, 110, 100, 90, 120, 60, 70],
    [120, 60, 90, 70, 100, 110, 130, 80],
    [120, 90, 70, 80, 100, 110, 60, 130],
    [90, 100, 110, 80, 60, 70, 130, 120],
])
# NOTE: this indicies only determined pValues, pValueSigmas, not the budget and cpa
ADVERTISER_INDICES = np.array([
    [0, 8, 16, 24, 32, 40, 6, 14],
    [1, 9, 17, 25, 33, 41, 7, 15],
    [2, 10, 18, 26, 34, 42, 22, 30],
    [3, 11, 19, 27, 35, 43, 23, 31],
    [4, 12, 20, 28, 36, 44, 38, 46],
    [5, 13, 21, 29, 37, 45, 39, 47],]
)


def create_shuffled_agent_indices(lf: pl.LazyFrame, seed: int = 42) -> np.ndarray:
    """
    Create shuffled agent indices grouped by advertiser category.
    
    Args:
        lf: Polars LazyFrame containing the campaign data
        seed: Random seed for reproducible shuffling
        
    Returns:
        numpy.ndarray: Array of shuffled advertiser indices with shape (num_categories, num_advertisers_per_category)
    """
    campaign_summary = (
        lf
        .group_by("advertiserCategoryIndex")
        .agg(
            pl.col("advertiserNumber").n_unique().alias("num_advertisers"),
            pl.col("budget").unique(),
            pl.col("CPAConstraint").unique(),
            pl.col("advertiserNumber").unique().alias("advertiser_index"),
        )
        .sort("advertiserCategoryIndex")
        .collect()
    )

    rng = np.random.Generator(np.random.PCG64(seed))

    agent_indices = np.vstack(campaign_summary["advertiser_index"].to_list())
    np.apply_along_axis(rng.shuffle, axis=0, arr=agent_indices)
    
    return agent_indices


BASELINE_AGENT_CATALOG: list[tuple[type, str, dict, dict, dict]] = [
    (
        BudgetPacerBiddingAgent,
        "BudgetPacer-Moderate",
        {
            "summary": "Balanced thresholds, moderate adjustments",
            "ideal_for": "Neutral budget pacing baseline",
        },
        {
            "low_spend_threshold": 0.70,
            "high_spend_threshold": 1.10,
            "increase_factor": 1.20,
            "decrease_factor": 0.70,
        },
        {},
    ),
    (
        BudgetPacerBiddingAgent,
        "BudgetPacer-Aggressive",
        {
            "summary": "Reacts early to underspend, tolerates mild overspend",
            "ideal_for": "Underspend-sensitive pacing",
        },
        {
            "low_spend_threshold": 0.90,
            "high_spend_threshold": 1.50,
            "increase_factor": 1.35,
            "decrease_factor": 0.80,
        },
        {},
    ),
    (
        BudgetPacerBiddingAgent,
        "BudgetPacer-Conservative",
        {
            "summary": "Only increases when deeply underspent, cuts quickly on overspend",
            "ideal_for": "Overspend-sensitive pacing",
        },
        {
            "low_spend_threshold": 0.50,
            "high_spend_threshold": 1.05,
            "increase_factor": 1.10,
            "decrease_factor": 0.55,
        },
        {},
    ),
    (
        BudgetPacerBiddingAgent,
        "BudgetPacer-TightControl",
        {
            "summary": "Narrow deadband with small frequent adjustments",
            "ideal_for": "Fine-grained pacing control",
        },
        {
            "low_spend_threshold": 0.80,
            "high_spend_threshold": 1.10,
            "increase_factor": 1.05,
            "decrease_factor": 0.90,
        },
        {},
    ),
    (
        BudgetPacerBiddingAgent,
        "BudgetPacer-LooseControl",
        {
            "summary": "Wide deadband with large infrequent corrections",
            "ideal_for": "Coarse-grained pacing control",
        },
        {
            "low_spend_threshold": 0.40,
            "high_spend_threshold": 1.60,
            "increase_factor": 1.40,
            "decrease_factor": 0.50,
        },
        {},
    ),
    (
        BudgetPacerBiddingAgent,
        "BudgetPacer-UnderspendFocused",
        {
            "summary": "Very sensitive to underspend, relaxed on overspend",
            "ideal_for": "Budget utilization maximization",
        },
        {
            "low_spend_threshold": 0.95,
            "high_spend_threshold": 1.30,
            "increase_factor": 1.25,
            "decrease_factor": 0.65,
        },
        {},
    ),
]


def get_baseline_agent_configs(seed: int = 42) -> list[tuple[type, str, dict, dict]]:
    """Return canonical baseline agent configs for evaluation loops.

    Each entry is a tuple containing the agent class, a human-readable name,
    keyword arguments passed to the constructor, and a campaign configuration
    dictionary containing budgets/CPAs/indices. The catalog uses deterministic
    budgets so evaluation comparisons remain reproducible.

    Example:
        >>> configs = get_baseline_agent_configs()
        >>> for cls, name, agent_kwargs, campaign_cfg in configs:
        ...     print(name, campaign_cfg["adv_indicies"][:3])

    Returns:
        list[tuple[type, str, dict, dict]]: Ready-to-instantiate agent configs.
    """

    configs: list[tuple[type, str, dict, dict]] = []

    for i, (agent_class, agent_name, meta, agent_kws, campaign_cfg) in enumerate(BASELINE_AGENT_CATALOG):
        merged_agent_kwargs = {**agent_kws}

        campaign_config = {
            **campaign_cfg,
            "budget": EVAL_BUDGETS[i],
            "cpa": EVAL_CPAS[i],
            "category": np.arange(len(EVAL_BUDGETS)),
            "adv_indicies": ADVERTISER_INDICES[i],
        }
        configs.append((agent_class, f"{agent_name}-env", merged_agent_kwargs, campaign_config))

    return configs


def describe_baseline_agents() -> pl.DataFrame:
    """Summarize baseline agent catalog with metadata for documentation tables."""

    rows = []
    for (_, agent_name, meta, agent_kwargs, _) in BASELINE_AGENT_CATALOG:
        rows.append(
            {
                "agent": agent_name,
                "summary": meta.get("summary", ""),
                "ideal_for": meta.get("ideal_for", ""),
                "default_kwargs": agent_kwargs,
            }
        )
    return pl.DataFrame(rows)
