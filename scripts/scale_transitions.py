"""Scale offline RL transitions with feature-group-aware state scaler.

State scaler — three groups:
- Context (bounded [0,1]): clip to [0, 1]
- Probability (pValue features): clip [0,1] → log(auto) → RobustScaler → SmoothClip
- Positive (everything else): log1p → SmoothClip

Action scaler (biased_softplus): Clip → Winsorize → RobustScaler(no-center, scale-only).
Reward: return-based scaling (Hsu et al., 2020).

No random jitter. No QuantileTransformer.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import draccus
import numpy as np
import polars as pl
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from rlbidder.constants import (
    CAMPAIGN_KEYS,
    REWARD_DENSE_COL,
    REWARD_SPARSE_COL,
    STATE_COLS_WITH_CPA_COMPLIANCE_RATIO,
    TIME_STEP_COL,
    TRAIN_FILE_PREFIX,
)
from rlbidder.data.io import display_file_summary
from rlbidder.data.preprocess import fit_and_scale_offline_rl_transitions
from rlbidder.data.scalers import (
    ClipTransformer,
    Log1pTransformer,
    LogTransformer,
    OrderPreservingColumnTransformer,
    ReturnScaledRewardTransformer,
    SmoothClipTransformer,
    WinsorizerTransformer,
)
from rlbidder.data.validation import validate_no_nulls_polars
from rlbidder.utils import configure_logging

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# ============================================================================
# Feature index groups for the 17-dim odev state
# (hard-coded; will be replaced by state_universe once integrated)
#
# Three categories:
#   context  — bounded [0, 1]: timeleft, bgtleft
#   prob     — pValue features (bounded probabilities)
#   positive — all other non-negative features (bids, costs, ratios, counts)
# ============================================================================
_COLS = STATE_COLS_WITH_CPA_COMPLIANCE_RATIO
_COL_IDX = {name: i for i, name in enumerate(_COLS)}

CONTEXT_INDICES: list[int] = [
    _COL_IDX["timeleft"],
    _COL_IDX["bgtleft"],
]

PROB_INDICES: list[int] = [
    _COL_IDX["avg_pValue_all"],
    _COL_IDX["avg_pValue_last_3"],
    _COL_IDX["pValue_mean"],
]

POSITIVE_INDICES: list[int] = sorted(
    set(range(len(_COLS))) - set(CONTEXT_INDICES) - set(PROB_INDICES)
)


def _verify_index_groups(state_dim: int) -> None:
    """Verify that feature index groups are disjoint and cover all dims."""
    groups = {
        "context": set(CONTEXT_INDICES),
        "prob": set(PROB_INDICES),
        "positive": set(POSITIVE_INDICES),
    }
    union = set().union(*groups.values())
    if union != set(range(state_dim)):
        missing = sorted(set(range(state_dim)) - union)
        extra = sorted(union - set(range(state_dim)))
        raise ValueError(f"Index groups incomplete. missing={missing}, extra={extra}")
    for a_name, a_set in groups.items():
        for b_name, b_set in groups.items():
            if a_name >= b_name:
                continue
            if a_set & b_set:
                raise ValueError(f"Overlap: {a_name} ∩ {b_name} = {sorted(a_set & b_set)}")


@dataclass
class Config:
    data_dir: Path = Path(__file__).parent.parent / "data"
    output_dir: str = "scaled_transitions"


@draccus.wrap()
def main(cfg: Config = Config()) -> None:
    logger.info("RL transition data scaling process started.")
    logger.info("State dimension: %d features", len(_COLS))

    data_dir = cfg.data_dir
    save_dir = data_dir / cfg.output_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    processed_dir = data_dir / "processed"
    logger.info("Loading training data from: %s (prefix: '%s')", processed_dir, TRAIN_FILE_PREFIX)
    display_file_summary(processed_dir, f"{TRAIN_FILE_PREFIX}*.parquet", max_display=10)

    lf_train = pl.scan_parquet(processed_dir / f"{TRAIN_FILE_PREFIX}*.parquet")
    n_rows = int(lf_train.select(pl.len()).collect().item())
    logger.info("Training rows to process: %d", n_rows)

    # ------------------------------------------------------------------
    # State scaler
    # ------------------------------------------------------------------
    _verify_index_groups(len(_COLS))
    logger.info("Setting up state scaler.")

    context_pipeline = Pipeline([
        ("clip01", ClipTransformer(min_value=0.0, max_value=1.0)),
    ])

    prob_pipeline = Pipeline([
        ("clip01", ClipTransformer(min_value=0.0, max_value=1.0)),
        ("log", LogTransformer(floor="auto", floor_quantile=0.03, min_floor=5e-9, eps=1.5e-9)),
        ("robust", RobustScaler(
            with_centering=True, with_scaling=True,
            quantile_range=(10.0, 95.0), unit_variance=False,
        )),
        ("smooth_clip", SmoothClipTransformer(clip=10.0)),
    ])

    positive_pipeline = Pipeline([
        ("log1p", Log1pTransformer()),
        ("smooth_clip", SmoothClipTransformer(clip=3.5)),
    ])

    state_scaler = OrderPreservingColumnTransformer(
        [
            ("context", context_pipeline, CONTEXT_INDICES),
            ("prob", prob_pipeline, PROB_INDICES),
            ("positive", positive_pipeline, POSITIVE_INDICES),
        ],
        remainder="passthrough",
    )

    # ------------------------------------------------------------------
    # Action scaler — strictly positive output for biased-softplus actor
    # ------------------------------------------------------------------
    logger.info("Setting up action scaler.")

    action_scaler = Pipeline([
        ("clip", ClipTransformer(min_value=0.1, max_value=None)),
        ("winsor", WinsorizerTransformer(quantile_range=(0.001, 0.999))),
        ("robust", RobustScaler(
            with_centering=False,
            with_scaling=True,
            quantile_range=(25, 75),
            unit_variance=False,
        )),
    ])

    # ------------------------------------------------------------------
    # Reward scalers — return-based scaling
    # ------------------------------------------------------------------
    logger.info("Setting up reward scalers.")

    lf_return_stds = (
        lf_train
        .group_by(["deliveryPeriodIndex", "advertiserNumber"])
        .agg(
            pl.col(TIME_STEP_COL).n_unique().alias("n_samples"),
            pl.col(REWARD_SPARSE_COL).sum().alias("return_sparse"),
            pl.col(REWARD_DENSE_COL).sum().alias("return_dense"),
        )
        .select(
            pl.col("return_sparse").std().alias("return_sparse_std"),
            pl.col("return_dense").std().alias("return_dense_std"),
        )
        .collect()
    )

    return_dense_std = lf_return_stds.select("return_dense_std").item()
    logger.info("return_dense_std: %s", return_dense_std)
    reward_dense_scaler = ReturnScaledRewardTransformer(
        return_std=return_dense_std,
        reward_scale=1.0,
        reward_bias=0.0,
        eps=np.finfo(np.float32).eps,
    )

    return_sparse_std = lf_return_stds.select("return_sparse_std").item()
    logger.info("return_sparse_std: %s", return_sparse_std)
    reward_sparse_scaler = ReturnScaledRewardTransformer(
        return_std=return_sparse_std,
        reward_scale=1.0,
        reward_bias=0.0,
        eps=np.finfo(np.float32).eps,
    )

    # ------------------------------------------------------------------
    # Fit and scale
    # ------------------------------------------------------------------
    logger.info("Fitting and scaling offline RL transitions.")
    df_scaled = fit_and_scale_offline_rl_transitions(
        lf=lf_train,
        campaign_keys=CAMPAIGN_KEYS,
        time_step_col=TIME_STEP_COL,
        state_scaler=state_scaler,
        action_scaler=action_scaler,
        reward_dense_scaler=reward_dense_scaler,
        reward_sparse_scaler=reward_sparse_scaler,
        save_dir=save_dir,
    )

    validate_no_nulls_polars(
        df_scaled,
        columns=[
            "state", "action", "next_state",
            "reward_dense", "reward_sparse",
            "reward_dense_scaled", "reward_sparse_scaled",
            "done", "cpa_compliance_ratio",
        ],
        label="scaled_transitions",
    )

    display_file_summary(save_dir, "*", max_display=5)
    logger.info("RL transition data scaling process finished.")


if __name__ == "__main__":
    configure_logging(level=logging.DEBUG)
    main()
