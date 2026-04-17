import logging
import re
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.base import TransformerMixin
from tqdm import tqdm

from rlbidder.constants import (
    CAMPAIGN_KEYS,
    STATE_ARRAY_COL,
    NEXT_STATE_ARRAY_COL,
    TIME_STEP_COL,
    PV_INDEX_COL,
    ACTION_COL,
    REWARD_SPARSE_COL,
    DONE_COL,
    CPA_COMPLIANCE_RATIO_COL,
    PACING_COMPLIANCE_RATIO_COL,
    TRAIN_FILE_PREFIX,
    TICK_FILE_PREFIX,
    RAW_TRAJ_FILE_GLOB,
    PERIOD_FILE_PREFIX,
    EVAL_FILE_PREFIX,
    TRAIN_PERIOD_FILE_PREFIX,
)
from rlbidder.state_universe.config import NUM_TICKS
from rlbidder.state_universe.builder import (
    add_state_universe_feature_columns,
    add_state_vector_column,
)
from rlbidder.state_universe.config import (
    DEFAULT_CONFIG,
    StateFeatureBuilderConfig,
    StateUniverseConfig,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def csv_to_parquet_lazy(data_dir: Path | str, remove_csv: bool = False) -> None:
    """
    Convert all CSV files in data_dir to Parquet format using Polars with lazy sink.
    Process files individually to avoid OOM issues.
    
    Args:
        data_dir (Path or str): Directory containing the CSV files.
        remove_csv (bool): Whether to remove CSV files after conversion. Defaults to False.
    """
    data_dir = Path(data_dir)
    csv_files = list(data_dir.glob("*.csv"))
    
    for csv_path in csv_files:
        logger.info("Converting %s to %s", csv_path, csv_path.with_suffix('.parquet'))
        parquet_path = csv_path.with_suffix('.parquet')
        # Process each file individually to avoid memory issues
        (
            pl
            .scan_csv(csv_path)
            .sink_parquet(parquet_path)
        )
        if remove_csv:
            csv_path.unlink()
            logger.info("Removed %s", csv_path)


def stepwise_aggregate_campaigns_per_period_and_sink(
    data_dir: Path | str,
    output_dir: Path | str,
    campaign_keys: list[str] = CAMPAIGN_KEYS,
) -> None:
    """
    Scan data_dir for all period-*.parquet files, aggregate metrics, and write results
    to new parquet files named eval-{period}.parquet.
    Args:
        data_dir: directory containing period-*.parquet files
        output_dir: directory to save the aggregated parquet files
        campaign_keys: list of columns to group by
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    if not output_dir.exists():
        output_dir.mkdir(parents=True, exist_ok=True)

    for parquet_file in data_dir.glob(f"{PERIOD_FILE_PREFIX}*.parquet"):
        output_path = Path(output_dir) / f"{EVAL_FILE_PREFIX}{parquet_file.name}"
        logger.info("Aggregating %s -> %s", parquet_file, output_path)
        (
            pl.scan_parquet(parquet_file)
            .sort(campaign_keys + [TIME_STEP_COL, PV_INDEX_COL])  # NOTE: sort pvIndex critical for correct agg order!
            .group_by(campaign_keys + [TIME_STEP_COL])
            .agg([
                pl.col("pValue"),
                pl.col("pValueSigma"),
                pl.col("leastWinningCost"),
                pl.col("bid"),
                pl.col("xi").alias("win_status"),
                (pl.col("cost") * pl.col("isExposed")).alias("cost"),
                (pl.col("conversionAction") * pl.col("isExposed")).alias("conversion"),
            ])
            .sort(campaign_keys + [TIME_STEP_COL])
            .sink_parquet(output_path)
        )
        
    logger.info("All files aggregated and sinked.")
       
        
def filter_campaign_data(
    lf: pl.LazyFrame,
    delivery_period_index: int,
    advertiser_numbers: list[int] | None = None,
) -> pl.LazyFrame:
    expr = pl.col("deliveryPeriodIndex") == delivery_period_index
    if advertiser_numbers is not None:
        expr = expr & pl.col("advertiserNumber").is_in(advertiser_numbers)
    return lf.filter(expr)


def aggregate_time_step_stats(
    lf: pl.LazyFrame,
    campaign_keys: list[str],
    timeStepIndexNum: int,
) -> pl.LazyFrame:
    lf_stats = (
        lf
        .with_columns(
            realAllCost=(
                (pl.col("isExposed") * pl.col("cost"))
                .sum()
                .over(campaign_keys)
            ),
            realAllConversion=(
                pl.col("conversionAction")
                .sum()
                .over(campaign_keys)
            ),
        )
        .group_by(campaign_keys + ["timeStepIndex"])
        .agg(
            realAllCost=pl.col("realAllCost").first(),
            realAllConversion=pl.col("realAllConversion").first(),
            bid_mean=pl.col("bid").mean(),
            leastWinningCost_mean=pl.col("leastWinningCost").mean(),
            conversionAction_mean=pl.col("conversionAction").mean(),
            xi_mean=pl.col("xi").mean(),
            pValue_mean=pl.col("pValue").mean(),
            timeStepIndex_volume=pl.len().cast(pl.Float64),
            remainingBudget=pl.col("remainingBudget").first(),
            action=(
                pl.when(pl.col("pValue").sum() > 0)
                .then(
                    pl.col("bid").sum() / pl.col("pValue").sum()
                )
                .otherwise(0)
            ),
            reward=(
                pl.col("conversionAction")
                .filter(pl.col("isExposed") == 1)
                .sum()
            ),
            reward_continuous=(
                pl.col("pValue")
                .filter(pl.col("isExposed") == 1)
                .sum()
            ),
            done=(
                pl.when(
                    (pl.col("timeStepIndex").first() == timeStepIndexNum - 1)
                    | (pl.col("isEnd").first() == 1)
                )
                .then(1)
                .otherwise(0)
            ),
            timeleft=((timeStepIndexNum - 1 - pl.col("timeStepIndex").first()) / (timeStepIndexNum - 1)),
            bgtleft=(
                pl.when(pl.col("budget") > 0)
                .then(pl.col("remainingBudget") / pl.col("budget"))
                .otherwise(0)
                .first()
            ),
        )
    )
    return lf_stats


def add_state_universe_columns(
    lf: pl.LazyFrame,
    campaign_keys: list[str],
    config: StateUniverseConfig | None = None,
) -> pl.LazyFrame:
    """Add all state universe history columns using the op-based Polars builder."""
    cfg = config or DEFAULT_CONFIG
    builder_cfg = StateFeatureBuilderConfig(
        group_cols=tuple(campaign_keys),
        order_col="timeStepIndex",
        ema_alpha=cfg.ema_alpha,
        base_to_raw_col={bf.name: bf.raw_col for bf in cfg.base_features},
    )
    return add_state_universe_feature_columns(
        lf.sort(campaign_keys + ["timeStepIndex"]),
        builder_cfg,
        config=cfg,
    )


def build_state_column(
    lf: pl.LazyFrame,
    config: StateUniverseConfig | None = None,
) -> pl.LazyFrame:
    """Pack state universe columns into a single array column."""
    return add_state_vector_column(lf, col_name=STATE_ARRAY_COL, config=config)


def build_next_state_column(
    lf: pl.LazyFrame,
    campaign_keys: list[str],
    config: StateUniverseConfig | None = None,
) -> pl.LazyFrame:
    """Build next_state by shifting each state column by -1 within campaign groups."""
    cfg = config or DEFAULT_CONFIG
    return lf.with_columns(
        **{NEXT_STATE_ARRAY_COL: pl.concat_arr([
            pl.col(col).shift(-1, fill_value=0).over(campaign_keys)
            for col in cfg.all_columns
        ])}
    )
    
    
def get_delivery_period_indices(data_dir: Path | str, prefix: str = PERIOD_FILE_PREFIX) -> list[int]:
    data_dir = Path(data_dir)
    pattern = re.compile(rf"{prefix}(\d+)\.parquet")
    indices = []
    for file in data_dir.glob(f"{prefix}*.parquet"):
        match = pattern.match(file.name)
        if match:
            indices.append(int(match.group(1)))
    return sorted(indices)


def calculate_terminal_pacing_penalty(
    lf: pl.LazyFrame,
    total_ticks: int = NUM_TICKS,
) -> pl.LazyFrame:
    """Pacing compliance ratio broadcast to all steps in a trajectory.

    Computes the raw ratio ``(1 - gap)`` at the terminal step (``done=1``)
    where ``gap = |bgtleft - timeleft|``, then broadcasts the same value
    to every step in the trajectory.

    The stored value is a pure ratio in [0, 1] -- no power-law exponent
    is applied here.  The exponent is applied at consumption time
    (training reward shaping or eval scoring).
    """
    traj_keys = ["deliveryPeriodIndex", "advertiserNumber"]

    timeleft_expr = 1.0 - pl.col("timeStepIndex").cast(pl.Float64) / (total_ticks - 1)
    cum_cost_expr = (
        pl.col("cost")
        .cum_sum()
        .over(traj_keys, order_by="timeStepIndex", descending=False)
    )
    bgtleft_expr = pl.when(pl.col("budget") > 0).then(
        (1.0 - cum_cost_expr / pl.col("budget")).clip(0.0, 1.0)
    ).otherwise(0.0)

    gap_expr = (bgtleft_expr - timeleft_expr).abs().clip(0.0, 1.0)
    ratio_expr = 1.0 - gap_expr

    terminal_ratio = (
        pl.when(pl.col("done") == 1)
        .then(ratio_expr)
        .otherwise(None)
    )

    return lf.with_columns(
        pacing_compliance_ratio=terminal_ratio
        .backward_fill()
        .over(traj_keys, order_by="timeStepIndex")
        .fill_null(1.0)
        .fill_nan(1.0),
    )


def create_training_data_for_all_periods(
    raw_dir: str | Path,
    processed_dir: str | Path,
    campaign_keys: list[str],
    timeStepIndexNum: int,
) -> None:
    """Process all period parquet files in raw_dir and write processed training data."""
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    period_indices = get_delivery_period_indices(raw_dir, prefix=PERIOD_FILE_PREFIX)

    for period_idx in period_indices:
        parquet_file = raw_dir / f"{PERIOD_FILE_PREFIX}{period_idx}.parquet"
        out_path = processed_dir / f"{TRAIN_PERIOD_FILE_PREFIX}{period_idx}.parquet"

        logger.info("Processing file: %s -> Writing to: %s", parquet_file, out_path)

        lf = pl.scan_parquet(parquet_file)
        lf = filter_campaign_data(lf, period_idx)
        lf = aggregate_time_step_stats(lf, campaign_keys, timeStepIndexNum)
        lf = add_state_universe_columns(lf, campaign_keys)

        lf = (
            lf
            .with_columns(
                next_bgtleft=pl.col("bgtleft").shift(-1).over(campaign_keys)
            )
            .with_columns(
                cost=(
                    pl.when(pl.col("done") == 1)
                    .then(pl.col("realAllCost") - (1 - pl.col("bgtleft")) * pl.col("budget"))
                    .otherwise((pl.col("bgtleft") - pl.col("next_bgtleft")) * pl.col("budget"))
                ),
                reward_sparse=pl.col("reward"),
                reward_dense=pl.col("reward_continuous"),
            )
            .drop("next_bgtleft")
        )

        # CPA compliance ratio is a context feature computed from cumulative costs
        lf = calculate_cpa_compliance_metrics(lf)
        lf = lf.with_columns(
            cpa_compliance_ratio=(
                pl.col("cpa_compliance_ratio")
                .shift(1, fill_value=0)
                .over(["deliveryPeriodIndex", "advertiserNumber"], order_by="timeStepIndex", descending=False)
            ),
        )
        lf = lf.pipe(calculate_terminal_pacing_penalty)
        lf = build_state_column(lf)
        lf = build_next_state_column(lf, campaign_keys)
        lf = lf.select(campaign_keys + ["timeStepIndex", "state", "reward_sparse", "reward_dense", "cost", "action", "next_state", "done", "cpa_compliance_ratio", PACING_COMPLIANCE_RATIO_COL])

        lf_final = lf.sort(campaign_keys + [TIME_STEP_COL])
        lf_final.sink_parquet(out_path, lazy=False, mkdir=True)

    logger.info("All files processed.")


def parse_tuple_str_to_array(df: pl.DataFrame, col_name: str, array_len: int) -> pl.DataFrame:
    """
    Convert a string column of tuple-like values to a fixed-length float array column.

    Args:
        df (pl.DataFrame): Input DataFrame.
        col_name (str): Name of the column to convert.
        array_len (int): Expected length of the array.

    Returns:
        pl.DataFrame: DataFrame with the converted column.
    """
    return df.with_columns(
        pl.col(col_name)
        .str.strip_chars_start("(")
        .str.strip_chars_end(")")
        .str.split(",")
        .list.eval(pl.element().str.strip_chars().cast(pl.Float64))
        .cast(pl.Array(pl.Float64, array_len))
        .alias(col_name)
    )


def shift_truncate_post_done(
    lf: pl.LazyFrame, 
    campaign_keys: list[str]
) -> pl.LazyFrame:
    """
    For each campaign trajectory, shift the 'done' column to refer to the next state,
    then truncate all rows after the first occurrence of 'done'==1 (i.e., episode end).
    This is useful for RL training data preparation to ensure no transitions after terminal states.

    Args:
        lf (pl.LazyFrame): Input LazyFrame containing RL trajectory data.
        campaign_keys (list[str]): Columns to group by (e.g., campaign identifiers).

    Returns:
        pl.LazyFrame: Processed LazyFrame with post-done rows removed.
    """
    lf = (
        lf
        .with_columns(
            done_cumcount=(
                pl.col("done")
                .cum_sum()
                .over(
                    campaign_keys, 
                    order_by="timeStepIndex", 
                    descending=False,
                )
            )
        )
        .filter(pl.col("done_cumcount") <= 1)
        .drop("done_cumcount")
    )
    return lf


def calculate_cpa_compliance_metrics(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Calculate CPA compliance metrics for trajectory data.
    
    Args:
        lf: LazyFrame with columns 'cost', 'reward_sparse', 'CPAConstraint',
            'deliveryPeriodIndex', 'advertiserNumber', 'timeStepIndex'
    
    Returns:
        LazyFrame with added columns: cum_cost, cum_conversions, ecpa, cpa_compliance_ratio
    """
    return (
        lf
        .with_columns(
            cum_cost=(
                pl.col("cost")
                .cum_sum()
                .over(["deliveryPeriodIndex", "advertiserNumber"], order_by="timeStepIndex", descending=False)
            ),
            cum_conversions=(
                pl.col("reward_sparse")
                .cum_sum()
                .over(["deliveryPeriodIndex", "advertiserNumber"], order_by="timeStepIndex", descending=False)
            )
        )
        .with_columns(
            ecpa=(
                pl.col("cum_cost") / pl.col("cum_conversions")
            )
        )
        .with_columns(
            # NOTE: this reflect what happens AFTER the action in current timestep, so it becomes a part of state from second timestep
            cpa_compliance_ratio=(
                (pl.col("CPAConstraint") / pl.col("ecpa")).fill_nan(0)
            )
        )
    )


_STATE_IDX = {
    "timeleft": 0,
    "bgtleft": 1,
    "avg_bid_all": 2,
    "avg_bid_last_3": 3,
    "avg_leastWinningCost_all": 4,
    "avg_pValue_all": 5,
    "avg_conversionAction_all": 6,
    "avg_xi_all": 7,
    "avg_leastWinningCost_last_3": 8,
    "avg_pValue_last_3": 9,
    "avg_conversionAction_last_3": 10,
    "avg_xi_last_3": 11,
    "pValue_mean": 12,
    "timeStepIndex_volume": 13,
    "last_3_timeStepIndexs_volume": 14,
    "historical_volume": 15,
}

_CUMULATIVE_MEAN_FEATURES = {
    "bid_mean": _STATE_IDX["avg_bid_all"],
    "leastWinningCost_mean": _STATE_IDX["avg_leastWinningCost_all"],
    "pValue_mean_tick": _STATE_IDX["avg_pValue_all"],
    "conversionAction_mean": _STATE_IDX["avg_conversionAction_all"],
    "xi_mean": _STATE_IDX["avg_xi_all"],
}


def recover_tick_features(
    raw_dir: str | Path,
    output_dir: str | Path,
    campaign_keys: list[str],
    state_dim: int = 16,
    fix_post_done: bool = True,
) -> None:
    """Recover per-tick features directly from raw trajectory parquet files.

    The raw AuctionNet trajectory dataset stores an aggregated 16-element
    state vector as a tuple string.  Features like ``avg_bid_all`` are
    cumulative means over previous ticks (shifted by 1).  This function
    parses those strings, inverts the cumulative-mean aggregation, and
    writes flat tick-level parquet files that can later be fed into
    ``create_training_data_from_recovered_ticks`` to build RL transitions.

    Recovery formula (for non-terminal ticks):

        ``x[t] = (t + 1) * next_state_all[t] - t * state_all[t]``

    Terminal ticks (``done=1``) have a null ``next_state`` in the raw data,
    so the per-tick value cannot be recovered and is filled with ``0.0``.
    This is safe because the rolling feature ops use ``shift(1)``, so the
    terminal tick's value never enters its own or any subsequent state vector.

    Features recovered per tick:
      - ``bid_mean``, ``leastWinningCost_mean``, ``conversionAction_mean``,
        ``xi_mean``, ``pValue_mean_tick`` (from cumulative-mean inversion)
      - ``pValue_mean`` (current-tick value, ``state[12]``)
      - ``timeStepIndex_volume`` (current-tick value, ``state[13]``)
      - ``remainingBudget`` (``state[1] * budget``)

    Args:
        raw_dir: Directory containing raw trajectory parquet files
            matching ``RAW_TRAJ_FILE_GLOB`` (e.g. ``autoBidding_aigb*.parquet``).
        output_dir: Directory to write recovered tick-level parquet files.
        campaign_keys: Campaign identifier columns carried through.
        state_dim: Number of elements in the original state tuple (default 16).
        fix_post_done: If True, remove spurious post-done rows.
    """
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for idx, parquet_file in enumerate(sorted(raw_dir.glob(RAW_TRAJ_FILE_GLOB))):
        out_path = output_dir / f"{TICK_FILE_PREFIX}{idx}.parquet"
        logger.info("Recovering tick features: %s -> %s", parquet_file, out_path)

        lf = pl.scan_parquet(parquet_file)

        lf = lf.rename({
            "reward": "reward_sparse",
            "reward_continuous": "reward_dense",
        })

        if fix_post_done:
            lf = shift_truncate_post_done(lf, campaign_keys)

        # next_state is null for terminal rows (done=1); fill with a
        # dummy tuple string so parse_tuple_str_to_array doesn't choke.
        # The actual values are ignored -- _recover_tick_features_from_df
        # outputs NaN for terminal ticks.
        dummy_tuple = "(" + ", ".join(["0.0"] * state_dim) + ")"
        lf = lf.with_columns(
            pl.col("next_state").fill_null(dummy_tuple)
        )

        lf = parse_tuple_str_to_array(lf, "state", state_dim)
        lf = parse_tuple_str_to_array(lf, "next_state", state_dim)

        df = lf.collect()
        df = _recover_tick_features_from_df(df, campaign_keys)
        df.write_parquet(out_path)

    logger.info("All tick-level files written to: %s", output_dir)


def _recover_tick_features_from_df(
    df: pl.DataFrame,
    campaign_keys: list[str],
) -> pl.DataFrame:
    """Invert aggregated state vectors to per-tick feature columns.

    Works on raw trajectory data where ``next_state`` is null for terminal
    rows (``done=1``).  Non-recoverable terminal-tick features are filled
    with ``0.0`` (they do not affect rolling/cumulative state features
    because the rolling feature ops use ``shift(1)``).
    """
    is_terminal = pl.col("done") == 1
    t_col = pl.col("timeStepIndex").cast(pl.Float64)

    cum_mean_exprs: list[pl.Expr] = []
    for feat_name, state_idx in _CUMULATIVE_MEAN_FEATURES.items():
        ns_all = pl.col("next_state").arr.get(state_idx)
        s_all = pl.col("state").arr.get(state_idx)
        # Terminal ticks have a dummy next_state (raw data is null).
        # Fill with 0 so that the rolling feature ops (which use shift(1))
        # are not affected -- the terminal tick's bid_mean etc. never
        # enters its own state vector or any subsequent row's.
        recovered = (
            pl.when(is_terminal)
            .then(pl.lit(0.0))
            .otherwise((t_col + 1) * ns_all - t_col * s_all)
            .alias(feat_name)
        )
        cum_mean_exprs.append(recovered)

    cost_expr = (
        pl.when(is_terminal)
        .then(
            pl.col("realAllCost")
            - (1 - pl.col("state").arr.get(_STATE_IDX["bgtleft"])) * pl.col("budget")
        )
        .otherwise(
            (
                pl.col("state").arr.get(_STATE_IDX["bgtleft"])
                - pl.col("next_state").arr.get(_STATE_IDX["bgtleft"])
            )
            * pl.col("budget")
        )
        .alias("cost")
    )

    return df.with_columns(
        *cum_mean_exprs,
        cost_expr,
        pl.col("state").arr.get(_STATE_IDX["pValue_mean"]).alias("pValue_mean"),
        pl.col("state").arr.get(_STATE_IDX["timeStepIndex_volume"]).alias("timeStepIndex_volume"),
        (pl.col("state").arr.get(_STATE_IDX["bgtleft"]) * pl.col("budget")).alias("remainingBudget"),
        timeleft=pl.col("state").arr.get(_STATE_IDX["timeleft"]),
        bgtleft=pl.col("state").arr.get(_STATE_IDX["bgtleft"]),
        # Preserve original raw state so the transition builder can
        # use it directly (avoids rare inconsistencies in the original
        # simulator data between avg_*_all and avg_*_last_3).
        raw_state=pl.col("state"),
    ).select(
        campaign_keys
        + [
            "timeStepIndex",
            "realAllCost",
            "realAllConversion",
            "bid_mean",
            "leastWinningCost_mean",
            "conversionAction_mean",
            "xi_mean",
            "pValue_mean",
            "pValue_mean_tick",
            "timeStepIndex_volume",
            "remainingBudget",
            "timeleft",
            "bgtleft",
            "action",
            "reward_sparse",
            "reward_dense",
            "cost",
            "done",
            "raw_state",
        ]
    )


def create_training_data_from_recovered_ticks(
    tick_dir: str | Path,
    processed_dir: str | Path,
    campaign_keys: list[str],
    state_cols: list[str] | None = None,
) -> None:
    """Build RL transition data from recovered tick-level parquet files.

    Takes tick-level files (``tick-*.parquet``) produced by
    ``recover_tick_features`` and constructs ``state`` / ``next_state``
    transition arrays using the state universe op-based builder, producing
    the canonical state_universe ordering consistent with online evaluation.

    Args:
        tick_dir: Directory containing ``tick-*.parquet`` files.
        processed_dir: Output directory for the transition parquet files.
        campaign_keys: Campaign identifier columns.
        state_cols: Unused, kept for API compatibility.
    """
    tick_dir = Path(tick_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    for parquet_file in sorted(tick_dir.glob(f"{TICK_FILE_PREFIX}*.parquet")):
        out_path = processed_dir / parquet_file.name.replace(TICK_FILE_PREFIX, TRAIN_FILE_PREFIX)
        logger.info("Building transitions from ticks: %s -> %s", parquet_file, out_path)

        lf = (
            pl.scan_parquet(parquet_file)
            .sort(campaign_keys + ["timeStepIndex"])
        )

        # Compute state universe history features from recovered tick columns
        lf = add_state_universe_columns(lf, campaign_keys)

        # CPA compliance ratio
        lf = calculate_cpa_compliance_metrics(lf)
        lf = lf.with_columns(
            cpa_compliance_ratio=(
                pl.col("cpa_compliance_ratio")
                .shift(1, fill_value=0)
                .over(
                    ["deliveryPeriodIndex", "advertiserNumber"],
                    order_by="timeStepIndex",
                    descending=False,
                )
            ),
        )
        lf = lf.pipe(calculate_terminal_pacing_penalty)

        lf = build_state_column(lf)
        lf = build_next_state_column(lf, campaign_keys)

        lf = lf.select(
            campaign_keys
            + [
                "timeStepIndex",
                "state",
                "reward_sparse",
                "reward_dense",
                "cost",
                "action",
                "next_state",
                "done",
                "cpa_compliance_ratio",
                PACING_COMPLIANCE_RATIO_COL,
            ]
        )

        lf_final = lf.sort(campaign_keys + [TIME_STEP_COL])
        lf_final.sink_parquet(out_path, lazy=False, mkdir=True)

    logger.info("All transition files written to: %s", processed_dir)


def create_training_data_for_all_trajectories(
    raw_dir: str | Path,
    processed_dir: str | Path,
    campaign_keys: list[str],
    state_dim: int = 16,
    fix_post_done: bool = True,
) -> None:
    """Legacy trajectory mode — prefer ``recovered_tick`` for canonical state ordering."""
    raise NotImplementedError(
        "Trajectory mode is deprecated. Use mode='recovered_tick' via "
        "create_training_data_from_recovered_ticks() which produces states "
        "in canonical state_universe ordering."
    )


def fit_and_scale_offline_rl_transitions(
    lf: pl.LazyFrame,
    campaign_keys: list[str],
    time_step_col: str,
    state_scaler: TransformerMixin,
    action_scaler: TransformerMixin,
    reward_dense_scaler: TransformerMixin,
    reward_sparse_scaler: TransformerMixin,
    save_dir: Path | str,
) -> pl.DataFrame:
    save_dir = Path(save_dir)
    if not save_dir.exists():
        save_dir.mkdir(parents=True, exist_ok=True)

    select_cols = campaign_keys + [time_step_col, "state", "action", "reward_dense", "reward_sparse", "next_state", "done", "cpa_compliance_ratio", "cost"]
    schema = lf.collect_schema()
    if PACING_COMPLIANCE_RATIO_COL in schema.names():
        select_cols = select_cols + [PACING_COMPLIANCE_RATIO_COL]
    df = lf.select(select_cols).collect()

    # Fit reward scalers on episode-level returns (must use episode aggregates,
    # not per-step values — e.g. QuantileReturnRewardTransformer fits P99 of
    # episode returns, which is ~9× larger than P99 of per-step rewards).
    ep_returns = df.group_by(campaign_keys).agg([
        pl.col("reward_dense").sum().alias("return_dense"),
        pl.col("reward_sparse").sum().alias("return_sparse"),
    ])
    reward_dense_scaler.fit(ep_returns["return_dense"].to_numpy())
    reward_sparse_scaler.fit(ep_returns["return_sparse"].to_numpy())
    if hasattr(reward_dense_scaler, "return_quantile_"):
        logger.info("reward_dense_scaler: return_quantile_=%.4f", reward_dense_scaler.return_quantile_)
    if hasattr(reward_sparse_scaler, "return_quantile_"):
        logger.info("reward_sparse_scaler: return_quantile_=%.4f", reward_sparse_scaler.return_quantile_)

    logger.debug("Fitting and transforming state...")
    scaled_state = state_scaler.fit_transform(df["state"].to_numpy())
    logger.debug("State scaling done. Shape: %s", scaled_state.shape)

    logger.debug("Transforming next_state...")
    scaled_next_state = state_scaler.transform(df["next_state"].to_numpy())
    logger.debug("Next state scaling done. Shape: %s", scaled_next_state.shape)

    logger.debug("Fitting and transforming action...")
    scaled_action = action_scaler.fit_transform(
        df[["action"]].to_numpy()  # Ensure action is 2D for scaler
    ).squeeze(1)
    logger.debug("Action scaling done. Shape: %s", scaled_action.shape)

    logger.debug("Fitting and transforming reward_dense...")
    scaled_reward_dense = reward_dense_scaler.transform(
        df[["reward_dense"]]  # Scaler already fitted on episode returns in scale_transitions.py
    ).squeeze(1)
    logger.debug("Reward dense scaling done. Shape: %s", scaled_reward_dense.shape)

    logger.debug("Fitting and transforming reward_sparse...")
    scaled_reward_sparse = reward_sparse_scaler.transform(
        df[["reward_sparse"]]  # Scaler already fitted on episode returns in scale_transitions.py
    ).squeeze(1)
    logger.debug("Reward sparse scaling done. Shape: %s", scaled_reward_sparse.shape)

    # Merge campaign/time columns and scaled data horizontally
    df_campaign = df[campaign_keys + [time_step_col]]
    out_dict: dict[str, pl.Series | np.ndarray] = {
        "state": scaled_state,
        "action": scaled_action,
        "reward_dense": df["reward_dense"],
        "reward_dense_scaled": scaled_reward_dense,
        "reward_sparse": df["reward_sparse"],
        "reward_sparse_scaled": scaled_reward_sparse,
        "next_state": scaled_next_state,
        "done": df["done"],
        "cpa_compliance_ratio": df["cpa_compliance_ratio"],
        "cost": df["cost"],
    }
    if PACING_COMPLIANCE_RATIO_COL in df.columns:
        out_dict[PACING_COMPLIANCE_RATIO_COL] = df[PACING_COMPLIANCE_RATIO_COL]
    df_scaled = pl.concat([df_campaign, pl.from_dict(out_dict)], how="horizontal")

    logger.info("Saving fitted scalers to: %s", save_dir)
    logger.debug("State scaler: %s", state_scaler)
    logger.debug("Action scaler: %s", action_scaler)
    logger.debug("Reward dense scaler: %s", reward_dense_scaler)
    logger.debug("Reward sparse scaler: %s", reward_sparse_scaler)
    joblib.dump(state_scaler, save_dir / "state_scaler.joblib")
    joblib.dump(action_scaler, save_dir / "action_scaler.joblib")
    joblib.dump(reward_dense_scaler, save_dir / "reward_dense_scaler.joblib")
    joblib.dump(reward_sparse_scaler, save_dir / "reward_sparse_scaler.joblib")

    df_scaled.write_parquet(save_dir / "scaled_transitions.parquet")
    logger.info("Scaled transitions saved to: %s", save_dir / "scaled_transitions.parquet")
    return df_scaled


def build_dt_trajectory_dataset(
    parquet_path: Path | str,
    output_path: Path | str,
    campaign_keys: list[str],
    reward_type: str = "reward_sparse",
    use_scaled_reward: bool = False,
    beta: float = 2.0,
    pacing_beta: float = 0.0,
) -> None:
    """Build Decision Transformer trajectory dataset from parquet files.

    Args:
        parquet_path: Path to input parquet files
        output_path: Path to save output npz file
        campaign_keys: List of campaign key columns
        reward_type: Type of reward column to use (default: "reward_sparse")
        use_scaled_reward: Whether to use the scaled reward column (default: False).
        beta: CPA penalty exponent (default: 2.0).
        pacing_beta: Pacing penalty exponent; 0 disables pacing penalty (default: 0.0).
    """
    logger.info("Scanning parquet files from: %s", parquet_path)
    lf = pl.scan_parquet(parquet_path)
    schema = lf.collect_schema()
    has_pacing = PACING_COMPLIANCE_RATIO_COL in schema.names()

    logger.info("Sorting and grouping data...")
    reward_column = f"{reward_type}_scaled" if use_scaled_reward else reward_type

    cpa_penalty_expr = (
        pl.when(pl.col(CPA_COMPLIANCE_RATIO_COL) > 0)
        .then(pl.col(CPA_COMPLIANCE_RATIO_COL).clip(0, 1).pow(beta))
        .otherwise(1.0)
    )
    if has_pacing and pacing_beta > 0:
        pacing_penalty_expr = pl.col(PACING_COMPLIANCE_RATIO_COL).clip(0, 1).pow(pacing_beta)
        penalty_expr = (cpa_penalty_expr * pacing_penalty_expr).alias("penalty")
    else:
        penalty_expr = cpa_penalty_expr.alias("penalty")

    lf = lf.with_columns(
        (pl.col("cost") / pl.col("budget")).alias("costs_normalized")
    )

    agg_exprs = [
        pl.col(STATE_ARRAY_COL),
        pl.col(ACTION_COL),
        pl.col(REWARD_SPARSE_COL),
        pl.col(reward_column).alias("reward"),
        pl.col(reward_type).alias("reward_rtg"),   # always raw, for RTG computation
        pl.col(DONE_COL),
        pl.len().alias("traj_len"),
        penalty_expr,
        pl.col(CPA_COMPLIANCE_RATIO_COL),
        pl.col("costs_normalized"),
    ]
    select_cols = [STATE_ARRAY_COL, ACTION_COL, REWARD_SPARSE_COL, "reward", "reward_rtg", DONE_COL, "traj_len", "penalty", CPA_COMPLIANCE_RATIO_COL, "costs_normalized"]

    states, actions, rewards_sparse, rewards, rewards_rtg, dones, traj_lens, penalties, cpa_compliance_ratios, costs = (
        lf.sort(campaign_keys + [TIME_STEP_COL])
        .group_by(campaign_keys, maintain_order=True)
        .agg(agg_exprs)
        .select(select_cols)
        .collect()
        .to_numpy()
        .T
    )

    logger.info("Calculating state mean and std...")
    all_states = (
        lf
        .select(STATE_ARRAY_COL)
        .collect()
        .to_series()
        .to_numpy()
    )
    state_mean = all_states.mean(axis=0)
    state_std = all_states.std(axis=0)

    # === Distribution statistics ===

    # Raw return distribution (rewards_rtg is always unscaled)
    traj_returns_raw = np.array([r.sum() for r in rewards_rtg], dtype=np.float32)
    logger.info(
        "Raw return distribution (%s):\n%s",
        reward_type,
        pl.Series(traj_returns_raw).describe(percentiles=(0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)),
    )
    if use_scaled_reward:
        traj_returns_scaled = np.array([r.sum() for r in rewards], dtype=np.float32)
        logger.info(
            "Scaled return distribution (%s_scaled):\n%s",
            reward_type,
            pl.Series(traj_returns_scaled).describe(percentiles=(0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)),
        )

    # Score-to-go distribution (matches TrajDataset._compute_score_rtgs)
    # rtg[0] = S_T = P_T * R_T  (full-episode score; use P90 as rtg_scale)
    score_rtg_max = np.array([
        float(pens[-1]) * float(np.cumsum(rews)[-1])
        for rews, pens in zip(rewards_rtg, penalties)
    ], dtype=np.float32)
    logger.info(
        "Score-to-go distribution (S_T = terminal_penalty × cumulative_raw_reward):\n%s",
        pl.Series(score_rtg_max).describe(percentiles=(0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)),
    )
    logger.info(
        "Recommended rtg_scale → P95: %.4f, P99: %.4f  "
        "(set ModelConfig.rtg_scale ≈ P95 in train_dt/gave/gas/qga.py)",
        float(np.percentile(score_rtg_max, 95)),
        float(np.percentile(score_rtg_max, 99)),
    )

    # Penalty distribution
    terminal_penalties = np.array([float(p[-1]) for p in penalties], dtype=np.float32)
    mean_step_penalties = np.array([float(p.mean()) for p in penalties], dtype=np.float32)
    cpa_compliant_frac = float((terminal_penalties >= 1.0).mean())
    logger.info(
        "Terminal CPA penalty (P_T) distribution:\n%s",
        pl.Series(terminal_penalties).describe(percentiles=(0.05, 0.25, 0.5, 0.75, 0.95)),
    )
    logger.info("CPA-compliant episodes (terminal_penalty >= 1.0): %.1f%%", cpa_compliant_frac * 100)
    logger.info(
        "Mean per-step penalty distribution:\n%s",
        pl.Series(mean_step_penalties).describe(percentiles=(0.05, 0.25, 0.5, 0.75, 0.95)),
    )

    # Trajectory length distribution
    traj_lens_arr = np.array(list(traj_lens), dtype=np.float32)
    logger.info(
        "Trajectory length distribution:\n%s",
        pl.Series(traj_lens_arr.flatten()).describe(percentiles=(0.05, 0.25, 0.5, 0.75, 0.95)),
    )

    logger.info("Saving processed trajectories to: %s", output_path)
    np.savez(
        output_path,
        states=np.array(list(states), dtype=object),
        actions=np.array(list(actions), dtype=object),
        rewards=np.array(list(rewards), dtype=object),           # scaled if use_scaled_reward=True, else same as rewards_raw
        rewards_raw=np.array(list(rewards_rtg), dtype=object),   # always raw (unscaled); used for score-to-go in TrajDataset
        dones=np.array(list(dones), dtype=object),
        traj_lens=np.array(list(traj_lens), dtype=object),
        state_mean=state_mean,
        state_std=state_std,
        penalties=np.array(list(penalties), dtype=object),
        cpa_compliance_ratios=np.array(list(cpa_compliance_ratios), dtype=object),
        costs=np.array(list(costs), dtype=object),
    )
    logger.info("Successfully saved trajectories to: %s", output_path)
