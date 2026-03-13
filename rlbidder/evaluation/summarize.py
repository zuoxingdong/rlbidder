import polars as pl


def summarize_agent_scores(
    df_agent_summaries: pl.DataFrame, 
    group_by_period: bool = False,
    return_intermediate: bool = False,
    use_best_advertiser: bool = False,
    filter_env_agents: bool = False,
) -> pl.DataFrame | tuple[pl.DataFrame, pl.DataFrame]:
    """Summarize agent scores across all rotations.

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
    
    agg_exprs: list[pl.Expr] = [
        pl.col(f"{prefix}_conversion").mean().alias("mean_returns"),
        pl.col(f"{prefix}_score").mean().alias("mean_score"),
        pl.col(f"{prefix}_budget_spent_ratio").mean().alias("mean_budget_spent_ratio"),
        pl.col(f"{prefix}_cpa_exceed_ratio").drop_nans().mean().alias("mean_cpa_exceed_ratio"),
    ]

    if has_pacing:
        agg_exprs.extend([
            pl.col(f"{prefix}_pacing_score").mean().alias("mean_pacing_score"),
            pl.col("mean_pacing_penalty").mean().alias("mean_pacing_penalty"),
        ])

    if has_action_jump_metrics:
        agg_exprs.extend([
            pl.col(f"{prefix}_action_mean_abs_delta_alpha").mean().alias("mean_action_mean_abs_delta_alpha"),
            pl.col(f"{prefix}_action_p95_abs_delta_alpha").mean().alias("mean_action_p95_abs_delta_alpha"),
            pl.col(f"{prefix}_action_jump_rate_rel").mean().alias("mean_action_jump_rate_rel"),
            pl.col(f"{prefix}_action_oscillation_rate").mean().alias("mean_action_oscillation_rate"),
        ])

    df_summary = df_per_rotation.group_by(group_cols).agg(agg_exprs).sort(group_cols)

    if return_intermediate:
        return df_summary, df_per_rotation
    return df_summary
