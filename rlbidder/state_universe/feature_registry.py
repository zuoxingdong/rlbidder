"""Feature registry — BaseFeatureDef and AuctionNet base feature definitions.

Each base feature declares which ops it participates in via ``ops``.
Column names are produced as ``{name}_{op}`` for each op in the tuple.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BaseFeatureDef:
    """Single base feature definition.

    Attributes:
        name: Base feature name used as prefix for ``{name}_{op}`` columns.
        raw_col: Raw DataFrame column name from AuctionNet data.
        ops: Which ops this base participates in; column order follows this tuple.
        scale: Scaling factor for log1p normalization in TrendOp.
        prob_like: If True, bounded [0, 1]; affects scaler index grouping.
    """

    name: str
    raw_col: str
    ops: tuple[str, ...] = ()
    scale: float = 1.0
    prob_like: bool = False


AUCTIONNET_BASE_FEATURES: tuple[BaseFeatureDef, ...] = (
    BaseFeatureDef(
        name="bid",
        raw_col="bid_mean",
        ops=("level_all", "level_last3", "ema", "trend"),
    ),
    BaseFeatureDef(
        name="lwc",
        raw_col="leastWinningCost_mean",
        ops=("level_all", "level_last3", "ema", "trend"),
    ),
    BaseFeatureDef(
        name="pvalue",
        raw_col="pValue_mean",
        ops=("level_all", "level_last3", "per_tick", "ema", "trend"),
        scale=1e-3,
        prob_like=True,
    ),
    BaseFeatureDef(
        name="conv_action",
        raw_col="conversionAction_mean",
        ops=("level_all", "level_last3", "ema", "trend"),
    ),
    BaseFeatureDef(
        name="xi",
        raw_col="xi_mean",
        ops=("level_all", "level_last3", "ema", "trend"),
    ),
    BaseFeatureDef(
        name="volume",
        raw_col="timeStepIndex_volume",
        ops=("per_tick", "level_last3_sum", "level_all_sum"),
    ),
)

DEFAULT_BASE_FEATURES: tuple[BaseFeatureDef, ...] = AUCTIONNET_BASE_FEATURES

__all__ = [
    "AUCTIONNET_BASE_FEATURES",
    "BaseFeatureDef",
    "DEFAULT_BASE_FEATURES",
]
