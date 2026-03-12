"""Data validation utilities for null/NaN/inf checking."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import polars as pl

logger = logging.getLogger(__name__)


def _count_bad_values(series: pl.Series) -> int:
    """Count null, NaN, and Inf values in a Polars Series.

    Handles scalar floats, Array[Float64] columns, and other dtypes.
    """
    import polars as pl

    null_count = int(series.null_count())
    dtype = series.dtype

    if dtype.is_float():
        null_count += int(series.is_nan().sum())
        null_count += int(series.is_infinite().sum())
    elif isinstance(dtype, pl.Array) and dtype.inner.is_float():  # type: ignore[union-attr]
        arr = series.to_numpy()
        null_count += int(np.isnan(arr).sum()) + int(np.isinf(arr).sum())

    return null_count


def validate_no_nulls_polars(
    df: pl.DataFrame | pl.LazyFrame,
    columns: list[str] | None = None,
    *,
    label: str = "data",
) -> None:
    """Check a Polars DataFrame/LazyFrame for null, NaN, or Inf values.

    Handles scalar float columns, Array[Float64] columns, and other dtypes.

    Args:
        df: DataFrame or LazyFrame to validate.
        columns: Columns to check. If None, checks all columns.
        label: Human-readable label for error messages.

    Raises:
        ValueError: If any null/NaN/Inf values are found.
    """
    import polars as pl

    if isinstance(df, pl.LazyFrame):
        df = df.collect()

    cols = columns if columns is not None else df.columns
    bad: dict[str, int] = {}
    for col in cols:
        count = _count_bad_values(df[col])
        if count > 0:
            bad[col] = count

    if bad:
        details = ", ".join(f"{col}: {cnt}" for col, cnt in bad.items())
        raise ValueError(
            f"[{label}] Found null/NaN/Inf values in {len(bad)} column(s): {details}"
        )

    logger.info("[%s] Validation passed: no nulls in %d column(s).", label, len(cols))


def validate_no_nulls_numpy(
    arrays: dict[str, np.ndarray],
    *,
    label: str = "data",
) -> None:
    """Check a dict of NumPy arrays for NaN or Inf values.

    Args:
        arrays: Mapping of name -> ndarray to validate.
        label: Human-readable label for error messages.

    Raises:
        ValueError: If any NaN or Inf values are found.
    """
    bad: dict[str, dict[str, int]] = {}
    for name, arr in arrays.items():
        if not np.issubdtype(arr.dtype, np.floating):
            continue
        nan_count = int(np.isnan(arr).sum())
        inf_count = int(np.isinf(arr).sum())
        if nan_count > 0 or inf_count > 0:
            bad[name] = {"nan": nan_count, "inf": inf_count}

    if bad:
        details = ", ".join(
            f"{name}: {counts['nan']} NaN + {counts['inf']} Inf"
            for name, counts in bad.items()
        )
        raise ValueError(
            f"[{label}] Found non-finite values in {len(bad)} array(s): {details}"
        )

    logger.info("[%s] Validation passed: no NaN/Inf in %d array(s).", label, len(arrays))
