"""builder.py — StateFeatureBuilder and Polars/NumPy orchestration via ops.

Delegates to op module; ``add_state_universe_feature_columns`` and
``compute_state_features_numpy`` are the two main entry points.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import polars as pl

from rlbidder.state_universe.config import (
    DEFAULT_CONFIG,
    NUM_TICKS,
    StateFeatureBuilderConfig,
    StateUniverseConfig,
)
from rlbidder.state_universe.op import ALL_OPS, NumpyOpContext, topo_sort_ops


# ============================================================================
# required_ops_for_features (selective compute)
# ============================================================================


def _closure_with_deps(op_name: str) -> frozenset[str]:
    """Transitive closure of op and its dependencies."""
    result: set[str] = {op_name}
    stack = [op_name]
    while stack:
        current = stack.pop()
        op = ALL_OPS.get(current)
        if op is None:
            continue
        for dep in op.dependencies:
            if dep not in result:
                result.add(dep)
                stack.append(dep)
    return frozenset(result)


def required_ops_for_features(
    feature_names: list[str],
    config: StateUniverseConfig,
) -> dict[str, frozenset[str]]:
    """For each base, return ops needed (closure of requested + deps)."""
    ctx = frozenset(config.context_features)
    result: dict[str, set[str]] = {}

    for col in feature_names:
        if col in ctx:
            continue
        for bf in config.base_features:
            for op_name in bf.ops:
                if col == f"{bf.name}_{op_name}":
                    needed = _closure_with_deps(op_name)
                    if bf.name not in result:
                        result[bf.name] = set(needed)
                    else:
                        result[bf.name] |= needed
                    break

    return {b: frozenset(ops) for b, ops in result.items()}


# ============================================================================
# add_state_universe_feature_columns (Polars backend)
# ============================================================================


def add_state_universe_feature_columns(
    lf: pl.LazyFrame,
    cfg: StateFeatureBuilderConfig | None = None,
    *,
    config: StateUniverseConfig | None = None,
) -> pl.LazyFrame:
    """Add all history feature columns (``{base}_{op}``) to the LazyFrame.

    Iterates over each base's declared ops in topological order.
    """
    su_cfg = config or DEFAULT_CONFIG
    if cfg is None:
        cfg = StateFeatureBuilderConfig(
            base_to_raw_col={bf.name: bf.raw_col for bf in su_cfg.base_features},
        )

    all_needed_ops: set[str] = set()
    for bf in su_cfg.base_features:
        all_needed_ops.update(bf.ops)

    ops_to_run = [op for op in topo_sort_ops() if op.name in all_needed_ops]

    for op in ops_to_run:
        exprs: list[pl.Expr] = []
        for bf in su_cfg.base_features:
            if op.name in bf.ops:
                exprs.append(op.apply_polars(bf, cfg))
        if exprs:
            lf = lf.with_columns(exprs)

    history_cols = list(su_cfg.history_columns)
    lf = lf.with_columns([
        pl.col(c).cast(pl.Float64).fill_null(0.0).fill_nan(0.0)
        for c in history_cols
    ])
    return lf


# ============================================================================
# compute_state_features_numpy (NumPy backend)
# ============================================================================


def _split_feature_name(
    col: str,
    config: StateUniverseConfig,
) -> tuple[str, str]:
    """Split ``{base}_{op}`` column name into (base, op)."""
    for bf in config.base_features:
        for op_name in bf.ops:
            if col == f"{bf.name}_{op_name}":
                return bf.name, op_name
    raise ValueError(f"Cannot split feature name '{col}' into (base, op)")


def compute_state_features_numpy(
    raw_by_base: dict[str, NDArray[np.floating]],
    *,
    cfg: StateFeatureBuilderConfig,
    tick_index: int,
    config: StateUniverseConfig | None = None,
) -> NDArray[np.floating]:
    """NumPy backend for history feature computation.

    Args:
        raw_by_base: ``{base_name: array}``, each shape ``(T, A)``.
        cfg: Builder config.
        tick_index: Current tick index to extract.
        config: State universe config. Uses DEFAULT_CONFIG if None.

    Returns:
        History features of shape ``(A, history_dim)``. Context features NOT included.
    """
    su_cfg = config or DEFAULT_CONFIG
    T, A = next(iter(raw_by_base.values())).shape
    tick_idx = np.arange(T, dtype=float)
    has_hist = (tick_idx >= 1.0)[:, None]

    all_needed_ops: set[str] = set()
    for bf in su_cfg.base_features:
        all_needed_ops.update(bf.ops)
    sorted_ops = [op for op in topo_sort_ops() if op.name in all_needed_ops]

    base_by_name = {bf.name: bf for bf in su_cfg.base_features}
    features: dict[str, dict[str, NDArray[np.floating]]] = {}

    for base_name in su_cfg.base_names():
        if base_name not in raw_by_base:
            continue
        base_def = base_by_name[base_name]
        raw = raw_by_base[base_name].astype(float, copy=True)
        ctx = NumpyOpContext(
            has_hist=has_hist,
            tick_index=tick_index,
            T=T,
            A=A,
            scale=base_def.scale,
        )

        intermediates: dict[str, NDArray[np.floating]] = {}
        for op in sorted_ops:
            if op.name not in base_def.ops:
                # Still compute if it's a dependency of a needed op
                needed_as_dep = any(
                    op.name in ALL_OPS[needed_op].dependencies
                    for needed_op in base_def.ops
                    if needed_op in ALL_OPS
                )
                if not needed_as_dep:
                    continue
            arr = op.apply_numpy(base_def, raw, cfg, intermediates, ctx)
            intermediates[op.name] = arr

        features[base_name] = intermediates

    cols = list(su_cfg.history_columns)
    feature_values = []
    for col in cols:
        base, op_name = _split_feature_name(col, su_cfg)
        feature_values.append(features[base][op_name][tick_index])

    out = np.stack(feature_values, axis=-1)
    f32_max = np.finfo(np.float32).max
    out = np.clip(out, -f32_max, f32_max)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# ============================================================================
# add_time_budget_columns
# ============================================================================


def add_time_budget_columns(
    lf: pl.LazyFrame,
    *,
    order_col: str = "timeStepIndex",
    total_ticks: int = NUM_TICKS,
    group_cols: tuple[str, ...] = (),
) -> pl.LazyFrame:
    """Add ``timeleft`` and ``bgtleft`` columns."""
    timeleft_expr = ((total_ticks - 1 - pl.col(order_col)) / (total_ticks - 1)).alias("timeleft")
    return lf.with_columns(timeleft_expr)


# ============================================================================
# add_state_vector_column
# ============================================================================


def add_state_vector_column(
    lf: pl.LazyFrame,
    *,
    col_name: str = "state",
    config: StateUniverseConfig | None = None,
) -> pl.LazyFrame:
    """Add a list/array column containing the full state vector in canonical order."""
    su_cfg = config or DEFAULT_CONFIG
    return lf.with_columns(
        pl.concat_arr([pl.col(c) for c in su_cfg.all_columns]).alias(col_name)
    )


# ============================================================================
# StateFeatureBuilder (high-level wrapper)
# ============================================================================


class StateFeatureBuilder:
    """Builder wrapping Polars and NumPy state feature computation."""

    def __init__(self, config: StateUniverseConfig | None = None) -> None:
        self._config = config or DEFAULT_CONFIG
        self._default_builder_cfg = StateFeatureBuilderConfig(
            base_to_raw_col={bf.name: bf.raw_col for bf in self._config.base_features},
        )

    def add_columns_polars(
        self,
        lf: pl.LazyFrame,
        *,
        group_cols: tuple[str, ...] | None = None,
        order_col: str | None = None,
    ) -> pl.LazyFrame:
        cfg = StateFeatureBuilderConfig(
            group_cols=group_cols or self._default_builder_cfg.group_cols,
            order_col=order_col or self._default_builder_cfg.order_col,
            base_to_raw_col=self._default_builder_cfg.base_to_raw_col,
        )
        return add_state_universe_feature_columns(lf, cfg, config=self._config)

    def compute_numpy(
        self,
        raw_by_base: dict[str, NDArray[np.floating]],
        *,
        tick_index: int,
    ) -> NDArray[np.floating]:
        return compute_state_features_numpy(
            raw_by_base,
            cfg=self._default_builder_cfg,
            tick_index=tick_index,
            config=self._config,
        )


__all__ = [
    "StateFeatureBuilder",
    "add_state_universe_feature_columns",
    "add_state_vector_column",
    "add_time_budget_columns",
    "compute_state_features_numpy",
    "required_ops_for_features",
]
