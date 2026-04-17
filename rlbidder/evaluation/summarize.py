import polars as pl


def summarize_agent_scores(
    df_agent_summaries: pl.DataFrame, 
    group_by_period: bool = False,
    return_intermediate: bool = False,
    use_best_advertiser: bool = False,
    filter_env_agents: bool = False,
) -> pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]:
    """Summarize agent scores across all rotations.

    Aggregation order: (1) avg over advertisers per run, (2) avg over
    rotate_index, (3) avg over seeds (last).

    Supports pacing and action-jump metrics when they are present in the
    input DataFrame (backwards-compatible with data that lacks them).
    """
    if filter_env_agents:
        df_agent_summaries = df_agent_summaries.filter(~pl.col("agent_name").str.contains("-env"))
    
    has_pacing = all(
        c in df_agent_summaries.columns
        for c in ["pacing_score_list", "pacing_penalty_list"]
    )
    has_action_jump_metrics = all(
        c in df_agent_summaries.columns
        for c in [
            "mean_abs_delta_alpha_list",
            "p95_abs_delta_alpha_list",
            "jump_rate_rel_list",
            "oscillation_rate_list",
        ]
    )

    select_exprs: list[pl.Expr] = [
        pl.col("agent_name"),
        pl.col("period"),
        pl.col("rotate_index"),
        pl.col("seed"),
        pl.col("score_list").list.get(pl.col("best_advertiser_idx")).alias("best_score"),
        pl.col("conversion_list").list.get(pl.col("best_advertiser_idx")).alias("best_conversion"),
        pl.col("budget_spent_ratio_list").list.get(pl.col("best_advertiser_idx")).alias("best_budget_spent_ratio"),
        pl.col("cpa_exceed_ratio_list").list.get(pl.col("best_advertiser_idx")).alias("best_cpa_exceed_ratio"),
        pl.col("score_list").list.mean().alias("mean_score"),
        pl.col("conversion_list").list.mean().alias("mean_conversion"),
        pl.col("budget_spent_ratio_list").list.mean().alias("mean_budget_spent_ratio"),
        pl.col("cpa_exceed_ratio_list").list.mean().alias("mean_cpa_exceed_ratio"),
    ]

    if has_pacing:
        select_exprs.extend([
            pl.col("pacing_score_list").list.get(pl.col("best_advertiser_idx")).alias("best_pacing_score"),
            pl.col("pacing_score_list").list.mean().alias("mean_pacing_score"),
            pl.col("pacing_penalty_list").list.mean().alias("mean_pacing_penalty"),
        ])

    if has_action_jump_metrics:
        select_exprs.extend([
            pl.col("mean_abs_delta_alpha_list").list.get(pl.col("best_advertiser_idx")).alias("best_action_mean_abs_delta_alpha"),
            pl.col("p95_abs_delta_alpha_list").list.get(pl.col("best_advertiser_idx")).alias("best_action_p95_abs_delta_alpha"),
            pl.col("jump_rate_rel_list").list.get(pl.col("best_advertiser_idx")).alias("best_action_jump_rate_rel"),
            pl.col("oscillation_rate_list").list.get(pl.col("best_advertiser_idx")).alias("best_action_oscillation_rate"),
            pl.col("mean_abs_delta_alpha_list").list.mean().alias("mean_action_mean_abs_delta_alpha"),
            pl.col("p95_abs_delta_alpha_list").list.mean().alias("mean_action_p95_abs_delta_alpha"),
            pl.col("jump_rate_rel_list").list.mean().alias("mean_action_jump_rate_rel"),
            pl.col("oscillation_rate_list").list.mean().alias("mean_action_oscillation_rate"),
        ])

    df_per_rotation = (
        df_agent_summaries
        .with_columns(
            best_advertiser_idx=pl.col("conversion_list").list.arg_max(),
        )
        .select(select_exprs)
    )

    group_cols = ["agent_name"]
    if group_by_period:
        group_cols = ["period", "agent_name"]

    prefix = "best" if use_best_advertiser else "mean"

    # Step 2: Average over rotate_index (keep seed)
    rotate_agg_exprs: list[pl.Expr] = [
        pl.col(f"{prefix}_conversion").mean().alias(f"{prefix}_conversion"),
        pl.col(f"{prefix}_score").mean().alias(f"{prefix}_score"),
        pl.col(f"{prefix}_budget_spent_ratio").mean().alias(f"{prefix}_budget_spent_ratio"),
        pl.col(f"{prefix}_cpa_exceed_ratio").drop_nans().mean().alias(f"{prefix}_cpa_exceed_ratio"),
    ]
    if has_pacing:
        rotate_agg_exprs.extend([
            pl.col(f"{prefix}_pacing_score").mean().alias(f"{prefix}_pacing_score"),
            pl.col("mean_pacing_penalty").mean().alias("mean_pacing_penalty"),
        ])
    if has_action_jump_metrics:
        rotate_agg_exprs.extend([
            pl.col(f"{prefix}_action_mean_abs_delta_alpha").mean().alias(f"{prefix}_action_mean_abs_delta_alpha"),
            pl.col(f"{prefix}_action_p95_abs_delta_alpha").mean().alias(f"{prefix}_action_p95_abs_delta_alpha"),
            pl.col(f"{prefix}_action_jump_rate_rel").mean().alias(f"{prefix}_action_jump_rate_rel"),
            pl.col(f"{prefix}_action_oscillation_rate").mean().alias(f"{prefix}_action_oscillation_rate"),
        ])

    rotate_group_cols = ["agent_name", "seed"]
    if group_by_period:
        rotate_group_cols = ["period", "agent_name", "seed"]
    df_after_rotate = df_per_rotation.group_by(rotate_group_cols).agg(rotate_agg_exprs)

    # Step 3: Average over seeds (last)
    seed_agg_exprs: list[pl.Expr] = [
        pl.col(f"{prefix}_conversion").mean().alias("mean_returns"),
        pl.col(f"{prefix}_score").mean().alias("mean_score"),
        pl.col(f"{prefix}_budget_spent_ratio").mean().alias("mean_budget_spent_ratio"),
        pl.col(f"{prefix}_cpa_exceed_ratio").drop_nans().mean().alias("mean_cpa_exceed_ratio"),
    ]
    if has_pacing:
        seed_agg_exprs.extend([
            pl.col(f"{prefix}_pacing_score").mean().alias("mean_pacing_score"),
            pl.col("mean_pacing_penalty").mean().alias("mean_pacing_penalty"),
        ])
    if has_action_jump_metrics:
        seed_agg_exprs.extend([
            pl.col(f"{prefix}_action_mean_abs_delta_alpha").mean().alias("mean_action_mean_abs_delta_alpha"),
            pl.col(f"{prefix}_action_p95_abs_delta_alpha").mean().alias("mean_action_p95_abs_delta_alpha"),
            pl.col(f"{prefix}_action_jump_rate_rel").mean().alias("mean_action_jump_rate_rel"),
            pl.col(f"{prefix}_action_oscillation_rate").mean().alias("mean_action_oscillation_rate"),
        ])

    df_summary = df_after_rotate.group_by(group_cols).agg(seed_agg_exprs).sort(group_cols)

    if return_intermediate:
        return df_summary, df_per_rotation
    return df_summary


def build_period_agent_table(
    df: pl.DataFrame,
    value_col: str = "mean_score",
    period_col: str = "period",
    agent_col: str = "agent_name",
    decimals: int = 2,
) -> pl.DataFrame:
    """Pivot to paper-style table: Method × Period, columns low→high, agents by avg score low→high."""
    pivot = df.pivot(
        index=agent_col,
        on=period_col,
        values=value_col,
        aggregate_function="mean",
    )
    period_cols = sorted([c for c in pivot.columns if c != agent_col])
    pivot = pivot.select([agent_col] + period_cols)
    # Sort agents by mean across periods (low → high, top → bottom)
    avg_col = "avg"
    pivot = pivot.with_columns(
        pl.concat_list(pl.col(c) for c in period_cols).list.mean().alias(avg_col)
    ).sort(avg_col)
    return pivot.with_columns(
        [pl.col(c).round(decimals) for c in period_cols]
        + [pl.col(avg_col).round(decimals)]
    ).select([agent_col] + period_cols + [avg_col])
