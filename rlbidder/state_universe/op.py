"""op.py — All Op classes with dual Polars and NumPy backends.

Ops: level_all, level_last3, level_all_sum, level_last3_sum, per_tick, ema, trend.

Each op is self-contained, declares dependencies, and provides
``apply_polars`` (one ``pl.Expr`` per feature) and ``apply_numpy`` (full T,A array).
"""

from __future__ import annotations

from dataclasses import dataclass
from graphlib import TopologicalSorter
from typing import TYPE_CHECKING, Protocol

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from rlbidder.state_universe.config import StateFeatureBuilderConfig
    from rlbidder.state_universe.feature_registry import BaseFeatureDef

# ============================================================================
# NumPy helpers
# ============================================================================

ROLLING_WINDOW: int = 3


def _np_shift(
    x: np.ndarray,
    periods: int,
    *,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Shift along time axis (axis=0). Positive = shift down (lag)."""
    if periods == 0:
        return x.copy()
    out = np.empty_like(x, dtype=float)
    if periods > 0:
        out[:periods] = fill_value
        out[periods:] = x[:-periods]
    else:
        p = -periods
        out[-p:] = fill_value
        out[:-p] = x[p:]
    return out


def _np_expanding_mean(x: np.ndarray) -> np.ndarray:
    """Expanding mean along axis 0. Fully vectorized."""
    cum_sum = np.cumsum(x, axis=0)
    cum_count = np.arange(1, x.shape[0] + 1, dtype=float)
    if x.ndim == 2:
        cum_count = cum_count[:, None]
    return cum_sum / cum_count


def _np_rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Rolling mean with min_periods=1 along axis 0. Vectorized."""
    pad_width = [(window - 1, 0)] + [(0, 0)] * (x.ndim - 1)
    padded = np.pad(x, pad_width, constant_values=0.0)
    windows = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
    s = np.sum(windows, axis=-1)
    count = np.minimum(np.arange(1, x.shape[0] + 1), window).astype(float)
    if x.ndim == 2:
        count = count[:, None]
    return s / count


def _np_rolling_sum(x: np.ndarray, window: int) -> np.ndarray:
    """Rolling sum with min_periods=1 along axis 0. Vectorized."""
    pad_width = [(window - 1, 0)] + [(0, 0)] * (x.ndim - 1)
    padded = np.pad(x, pad_width, constant_values=0.0)
    windows = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
    return np.sum(windows, axis=-1).astype(float)


def _np_ewm_mean(x: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential moving average with adjust=False, min_samples=1.

    Delegates to pandas for speed. Supports (T,) and (T, A) arrays.
    """
    import pandas as pd

    if x.ndim == 1:
        return pd.Series(x).ewm(
            alpha=alpha, adjust=False, min_periods=1,
        ).mean().to_numpy(copy=False)
    return pd.DataFrame(x, copy=False).ewm(
        alpha=alpha, adjust=False, min_periods=1,
    ).mean().to_numpy(copy=False)


def _np_log1p_scaled(x: np.ndarray, scale: float) -> np.ndarray:
    """Compute ``log1p(clip(x, 0) / scale)``."""
    return np.log1p(np.clip(x, 0.0, None) / scale)


# ============================================================================
# Shared Polars helpers
# ============================================================================


def _pl_raw_expr(
    feature: BaseFeatureDef,
    cfg: StateFeatureBuilderConfig,
) -> tuple[pl.Expr, list[str], str]:
    """Common Polars preamble: cast to f64, return (expr, groups, order_col)."""
    raw_col = cfg.base_to_raw_col[feature.name]
    g = list(cfg.group_cols)
    t = cfg.order_col
    x = pl.col(raw_col).cast(pl.Float64)
    return x, g, t


def _pl_log1p_scaled(x: pl.Expr, scale: float) -> pl.Expr:
    return (x.clip(lower_bound=0.0) / scale).log1p()


# ============================================================================
# NumPy context for op.apply_numpy
# ============================================================================


@dataclass(frozen=True, slots=True)
class NumpyOpContext:
    """Context passed to ``op.apply_numpy``."""

    has_hist: np.ndarray  # (T, 1) bool: tick >= 1
    tick_index: int
    T: int
    A: int
    scale: float


# ============================================================================
# Op protocol
# ============================================================================


class Op(Protocol):
    name: str
    dependencies: tuple[str, ...]

    def apply_polars(
        self,
        feature: BaseFeatureDef,
        cfg: StateFeatureBuilderConfig,
    ) -> pl.Expr: ...

    def apply_numpy(
        self,
        feature: BaseFeatureDef,
        raw: np.ndarray,
        cfg: StateFeatureBuilderConfig,
        intermediates: dict[str, np.ndarray],
        ctx: NumpyOpContext,
    ) -> np.ndarray: ...


# ============================================================================
# LevelAllOp — expanding mean, shift(1)
# ============================================================================


class LevelAllOp:
    """Expanding mean of all history, shifted by 1."""

    name = "level_all"
    dependencies: tuple[str, ...] = ()

    def apply_polars(
        self,
        feature: BaseFeatureDef,
        cfg: StateFeatureBuilderConfig,
    ) -> pl.Expr:
        x, g, t = _pl_raw_expr(feature, cfg)
        level = (
            x.cum_sum()
            .truediv(pl.arange(1, pl.len() + 1))
            .fill_nan(0.0)
            .fill_null(0.0)
        )
        return (
            level
            .shift(1, fill_value=0.0)
            .over(g, order_by=t)
            .alias(f"{feature.name}_level_all")
        )

    def apply_numpy(
        self,
        feature: BaseFeatureDef,
        raw: np.ndarray,
        cfg: StateFeatureBuilderConfig,
        intermediates: dict[str, np.ndarray],
        ctx: NumpyOpContext,
    ) -> np.ndarray:
        return _np_shift(_np_expanding_mean(raw), 1, fill_value=0.0)


# ============================================================================
# LevelLast3Op — rolling mean (window=3), shift(1)
# ============================================================================


class LevelLast3Op:
    """Rolling mean of last 3 ticks, shifted by 1."""

    name = "level_last3"
    dependencies: tuple[str, ...] = ()

    def apply_polars(
        self,
        feature: BaseFeatureDef,
        cfg: StateFeatureBuilderConfig,
    ) -> pl.Expr:
        x, g, t = _pl_raw_expr(feature, cfg)
        return (
            x.rolling_mean(window_size=ROLLING_WINDOW, min_samples=1)
            .shift(1, fill_value=0.0)
            .over(g, order_by=t)
            .alias(f"{feature.name}_level_last3")
        )

    def apply_numpy(
        self,
        feature: BaseFeatureDef,
        raw: np.ndarray,
        cfg: StateFeatureBuilderConfig,
        intermediates: dict[str, np.ndarray],
        ctx: NumpyOpContext,
    ) -> np.ndarray:
        return _np_shift(_np_rolling_mean(raw, ROLLING_WINDOW), 1, fill_value=0.0)


# ============================================================================
# LevelAllSumOp — cumulative sum, shift(1)
# ============================================================================


class LevelAllSumOp:
    """Cumulative sum of all history, shifted by 1."""

    name = "level_all_sum"
    dependencies: tuple[str, ...] = ()

    def apply_polars(
        self,
        feature: BaseFeatureDef,
        cfg: StateFeatureBuilderConfig,
    ) -> pl.Expr:
        x, g, t = _pl_raw_expr(feature, cfg)
        return (
            x.cum_sum()
            .shift(1, fill_value=0.0)
            .cast(pl.Float64)
            .over(g, order_by=t)
            .alias(f"{feature.name}_level_all_sum")
        )

    def apply_numpy(
        self,
        feature: BaseFeatureDef,
        raw: np.ndarray,
        cfg: StateFeatureBuilderConfig,
        intermediates: dict[str, np.ndarray],
        ctx: NumpyOpContext,
    ) -> np.ndarray:
        return _np_shift(np.cumsum(raw.astype(float), axis=0), 1, fill_value=0.0)


# ============================================================================
# LevelLast3SumOp — rolling sum (window=3), shift(1)
# ============================================================================


class LevelLast3SumOp:
    """Rolling sum of last 3 ticks, shifted by 1."""

    name = "level_last3_sum"
    dependencies: tuple[str, ...] = ()

    def apply_polars(
        self,
        feature: BaseFeatureDef,
        cfg: StateFeatureBuilderConfig,
    ) -> pl.Expr:
        x, g, t = _pl_raw_expr(feature, cfg)
        return (
            x.rolling_sum(window_size=ROLLING_WINDOW, min_samples=1)
            .shift(1, fill_value=0.0)
            .cast(pl.Float64)
            .over(g, order_by=t)
            .alias(f"{feature.name}_level_last3_sum")
        )

    def apply_numpy(
        self,
        feature: BaseFeatureDef,
        raw: np.ndarray,
        cfg: StateFeatureBuilderConfig,
        intermediates: dict[str, np.ndarray],
        ctx: NumpyOpContext,
    ) -> np.ndarray:
        return _np_shift(_np_rolling_sum(raw, ROLLING_WINDOW), 1, fill_value=0.0)


# ============================================================================
# PerTickOp — current-tick raw value (NO shift)
# ============================================================================


class PerTickOp:
    """Current-tick raw value. No shift — this is a live observation."""

    name = "per_tick"
    dependencies: tuple[str, ...] = ()

    def apply_polars(
        self,
        feature: BaseFeatureDef,
        cfg: StateFeatureBuilderConfig,
    ) -> pl.Expr:
        x, _g, _t = _pl_raw_expr(feature, cfg)
        return x.alias(f"{feature.name}_per_tick")

    def apply_numpy(
        self,
        feature: BaseFeatureDef,
        raw: np.ndarray,
        cfg: StateFeatureBuilderConfig,
        intermediates: dict[str, np.ndarray],
        ctx: NumpyOpContext,
    ) -> np.ndarray:
        return raw.astype(float, copy=True)


# ============================================================================
# EmaOp — exponential moving average, shift(1)  (opt-in)
# ============================================================================


class EmaOp:
    """EMA with alpha from config, shifted by 1."""

    name = "ema"
    dependencies: tuple[str, ...] = ()

    def apply_polars(
        self,
        feature: BaseFeatureDef,
        cfg: StateFeatureBuilderConfig,
    ) -> pl.Expr:
        x, g, t = _pl_raw_expr(feature, cfg)
        ema = x.ewm_mean(alpha=cfg.ema_alpha, adjust=False, min_samples=1)
        return (
            ema
            .shift(1, fill_value=0.0)
            .over(g, order_by=t)
            .alias(f"{feature.name}_ema")
        )

    def apply_numpy(
        self,
        feature: BaseFeatureDef,
        raw: np.ndarray,
        cfg: StateFeatureBuilderConfig,
        intermediates: dict[str, np.ndarray],
        ctx: NumpyOpContext,
    ) -> np.ndarray:
        return _np_shift(_np_ewm_mean(raw, cfg.ema_alpha), 1, fill_value=0.0)


# ============================================================================
# TrendOp — log1p_scaled(ema) - log1p_scaled(level_all)  (opt-in)
# ============================================================================


class TrendOp:
    """Trend: ``log1p_scaled(ema) - log1p_scaled(level_all)``, gated by has_hist."""

    name = "trend"
    dependencies = ("ema", "level_all")

    def apply_polars(
        self,
        feature: BaseFeatureDef,
        cfg: StateFeatureBuilderConfig,
    ) -> pl.Expr:
        g = list(cfg.group_cols)
        t = cfg.order_col
        scale = feature.scale
        col_a = f"{feature.name}_ema"
        col_b = f"{feature.name}_level_all"

        tick_idx = (
            pl.col(t).rank(method="dense").over(g, order_by=t).cast(pl.Int64) - 1
        )
        raw = (
            _pl_log1p_scaled(pl.col(col_a), scale)
            - _pl_log1p_scaled(pl.col(col_b), scale)
        )
        return (
            pl.when(tick_idx >= 1)
            .then(raw)
            .otherwise(0.0)
            .fill_nan(0.0)
            .alias(f"{feature.name}_trend")
        )

    def apply_numpy(
        self,
        feature: BaseFeatureDef,
        raw: np.ndarray,
        cfg: StateFeatureBuilderConfig,
        intermediates: dict[str, np.ndarray],
        ctx: NumpyOpContext,
    ) -> np.ndarray:
        trend = (
            _np_log1p_scaled(intermediates["ema"], feature.scale)
            - _np_log1p_scaled(intermediates["level_all"], feature.scale)
        )
        return np.nan_to_num(trend, nan=0.0, posinf=0.0, neginf=0.0) * ctx.has_hist


# ============================================================================
# OPS registry and topological sort
# ============================================================================

ALL_OPS: dict[str, Op] = {
    op.name: op  # type: ignore[misc]
    for op in (
        LevelAllOp(),
        LevelLast3Op(),
        LevelAllSumOp(),
        LevelLast3SumOp(),
        PerTickOp(),
        EmaOp(),
        TrendOp(),
    )
}


def topo_sort_ops(ops: list[Op] | tuple[Op, ...] | None = None) -> list[Op]:
    """Return ops in topological order using op.dependencies."""
    if ops is None:
        ops = list(ALL_OPS.values())
    op_set = {o.name: o for o in ops}
    graph: dict[str, set[str]] = {
        o.name: {d for d in o.dependencies if d in op_set}
        for o in ops
    }
    ts: TopologicalSorter[str] = TopologicalSorter(graph)
    return [op_set[name] for name in ts.static_order() if name in op_set]


def get_op(name: str) -> Op | None:
    return ALL_OPS.get(name)  # type: ignore[return-value]


__all__ = [
    "ALL_OPS",
    "EmaOp",
    "LevelAllOp",
    "LevelAllSumOp",
    "LevelLast3Op",
    "LevelLast3SumOp",
    "NumpyOpContext",
    "Op",
    "PerTickOp",
    "ROLLING_WINDOW",
    "TrendOp",
    "get_op",
    "topo_sort_ops",
]
