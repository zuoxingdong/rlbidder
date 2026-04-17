from abc import ABC, abstractmethod
from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.utils.validation import FLOAT_DTYPES, check_array, check_is_fitted


class BaseScaler(ABC, BaseEstimator, TransformerMixin):
    @abstractmethod
    def fit(self, data: np.ndarray) -> Self:  # pragma: no cover - abstract interface
        raise NotImplementedError

    @abstractmethod
    def transform(self, data: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    @abstractmethod
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


def _safe_tanh(x: np.ndarray, eps: float | None = None) -> np.ndarray:
    """
    Applies tanh to x and clamps the result to (-1 + eps, 1 - eps).
    If eps is None, use a default based on x's dtype.
    """
    if eps is None:
        # Use machine epsilon for the dtype of x
        eps = np.finfo(x.dtype).eps if np.issubdtype(x.dtype, np.floating) else 1e-6
    lim = 1.0 - eps
    y = np.tanh(x)
    return np.clip(y, -lim, lim)


def _safe_atanh(x: np.ndarray, eps: float | None = None) -> np.ndarray:
    """
    Applies arctanh to x after clamping to (-1 + eps, 1 - eps).
    If eps is None, use a default based on x's dtype.
    """
    if eps is None:
        eps = np.finfo(x.dtype).eps if np.issubdtype(x.dtype, np.floating) else 1e-6
    lim = 1.0 - eps
    return np.arctanh(np.clip(x, -lim, lim))


def _safe_log1p(x: np.ndarray, eps: float | None = None) -> np.ndarray:
    """
    Applies log1p to x and clamps the result to (eps, inf).
    If eps is None, use a default based on x's dtype.
    """
    if eps is None:
        # Use machine epsilon for the dtype of x
        eps = np.finfo(x.dtype).eps if np.issubdtype(x.dtype, np.floating) else 1e-6
    return np.log1p(np.clip(x, eps, None))


def _safe_expm1(x: np.ndarray, eps: float | None = None) -> np.ndarray:
    if eps is None:
        # Use machine epsilon for the dtype of x
        eps = np.finfo(x.dtype).eps if np.issubdtype(x.dtype, np.floating) else 1e-6
        
    # Lower bound for z, derived from the inverse log1p(eps)
    x_min = np.log1p(eps)

    # Upper bound for z, to prevent exp(z) from overflowing
    # np.expm1(z) is essentially np.exp(z) for large z.
    # The largest z for which np.exp(z) is not infinity.
    # np.finfo(dtype).max is the max representable float. exp(z) should not exceed this.
    # So, z should not exceed log(np.finfo(dtype).max).
    # (Actually, expm1(z) = exp(z) - 1, so exp(z) = expm1(z) + 1.
    # If expm1(z) can go up to np.finfo(dtype).max, then exp(z) can go up to np.finfo(dtype).max + 1.
    # So z_max could be np.log(np.finfo(dtype).max + 1).
    # However, np.log(big_num + 1) is very close to np.log(big_num).
    # And numpy's expm1 itself handles large inputs gracefully by returning inf.
    # Let's use the threshold where exp(z) itself is on the verge of inf.
    x_max = np.log(np.finfo(x.dtype).max) # Approx 709.78 for float64

    x_clipped = np.clip(x, x_min, x_max)
    return np.expm1(x_clipped)


class TanhTransformer(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer for tanh and safe arctanh.
    """
    def __init__(self, eps: float = float(np.finfo(np.float32).eps)) -> None:
        self.eps = eps

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        # No fitting necessary for tanh/arctanh
        self.is_fitted_ = True  # convention: trailing underscore
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return _safe_tanh(X, eps=self.eps)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return _safe_atanh(X, eps=self.eps)
    
    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class Log1pTransformer(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer for log1p and expm1 with safe handling for non-negative input.
    """
    def __init__(self, eps: float = float(np.finfo(np.float32).eps)) -> None:
        self.eps = eps

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        # No fitting necessary for log1p/expm1
        self.is_fitted_ = True  # convention: trailing underscore
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        # Ensure all values are >= 0 (within a small epsilon)
        if np.any(X < -self.eps):
            raise ValueError("Log1pTransformer input contains negative values.")
        return _safe_log1p(X, eps=self.eps)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return _safe_expm1(X, eps=self.eps)
    
    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class LogTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer for log transform on non-negative inputs.

    Applies: log(max(x, floor) + eps). Supports floor="auto" which learns
    a per-feature floor from quantiles during fit.

    Parameters
    ----------
    eps : float
        Small epsilon added before log to prevent -inf.
    floor : float | str | None
        Static floor value, "auto" to learn from data, or None for 0.
    floor_quantile : float
        Quantile used when floor="auto".
    min_floor : float
        Minimum floor value (safety bound for auto mode).
    """

    def __init__(
        self,
        eps: float = 1e-8,
        *,
        floor: float | str | None = 0.0,
        floor_quantile: float = 0.01,
        min_floor: float = 1e-8,
    ) -> None:
        self.eps = float(eps)
        self.floor = floor
        self.floor_quantile = float(floor_quantile)
        self.min_floor = float(min_floor)

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        X = check_array(X, copy=False, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        if self.eps <= 0:
            raise ValueError("eps must be > 0.")
        if self.floor is not None and self.floor != "auto" and float(self.floor) < 0:
            raise ValueError("floor must be >= 0, 'auto', or None.")
        if not (0.0 < self.floor_quantile < 1.0):
            raise ValueError("floor_quantile must be in (0, 1).")
        if self.min_floor <= 0:
            raise ValueError("min_floor must be > 0.")
        if np.any(X < 0):
            raise ValueError("LogTransformer input contains negative values.")
        if self.floor == "auto":
            quantile_floor = np.quantile(X.astype(np.float64), self.floor_quantile, axis=0)
            self.floor_ = np.maximum(quantile_floor, self.min_floor)
        elif self.floor is None:
            self.floor_ = 0.0
        else:
            self.floor_ = float(self.floor)
        self.n_features_in_ = X.shape[1]
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ("is_fitted_", "n_features_in_", "floor_"))
        X = check_array(X, copy=False, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}.")
        if np.any(X < 0):
            raise ValueError("LogTransformer input contains negative values.")
        X = np.maximum(X, self.floor_)
        return np.log(X + self.eps)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ("is_fitted_", "n_features_in_"))
        X = check_array(X, copy=False, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}.")
        return np.clip(np.exp(X) - self.eps, 0, None)

    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class LogitTransformer(BaseEstimator, TransformerMixin):
    """
    Logit transform for probabilities: log(p / (1-p)).

    No fit required; same mapping at train and eval (OOD-robust).
    Use with ClipTransformer(min_value=eps, max_value=1-eps) to avoid logit(0) and logit(1).
    """

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        p = np.clip(X, self.eps, 1.0 - self.eps)
        return np.log(p / (1.0 - p))

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-np.clip(X, -500, 500)))

    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class LogProbTransformer(LogTransformer):
    """Convenience wrapper: LogTransformer with floor="auto"."""

    def __init__(
        self,
        eps: float = 1e-8,
        floor: float | str = "auto",
        floor_quantile: float = 0.01,
        min_floor: float = 1e-8,
    ) -> None:
        super().__init__(eps=eps, floor=floor, floor_quantile=floor_quantile, min_floor=min_floor)


class MedianDivTransformer(BaseEstimator, TransformerMixin):
    """Divide by per-feature median (learned during fit).

    Parameters
    ----------
    eps : float
        Numerical safety epsilon.
    ignore_nonpositive : bool
        If True, compute median using only strictly positive values.
    min_median : float
        Lower bound for learned median to avoid division by near-zero.
    """

    def __init__(
        self,
        eps: float = float(np.finfo(np.float32).eps),
        *,
        ignore_nonpositive: bool = True,
        min_median: float = 1e-12,
    ) -> None:
        self.eps = float(eps)
        self.ignore_nonpositive = bool(ignore_nonpositive)
        self.min_median = float(min_median)

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        X = check_array(X, copy=False, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        if self.min_median <= 0:
            raise ValueError("min_median must be > 0.")
        if self.eps <= 0:
            raise ValueError("eps must be > 0.")
        medians: list[float] = []
        for j in range(X.shape[1]):
            col = X[:, j]
            if self.ignore_nonpositive:
                col = col[col > 0]
            if col.size == 0:
                raise ValueError(
                    "MedianDivTransformer.fit found no positive values for at least one feature."
                )
            medians.append(max(float(np.median(col)), self.min_median))
        self.median_ = np.asarray(medians, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ("is_fitted_", "n_features_in_", "median_"))
        X = check_array(X, copy=False, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}.")
        return X / self.median_

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ("is_fitted_", "n_features_in_", "median_"))
        X = check_array(X, copy=False, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}.")
        return X * self.median_

    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class AffineTransformer(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer for general affine transformation: X * scale + bias.
    """
    def __init__(self, scale: float | np.ndarray, bias: float | np.ndarray) -> None:
        self.scale = scale
        self.bias = bias

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return X * self.scale + self.bias

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return (X - self.bias) / self.scale
    
    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class ClipTransformer(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer that clips values to a specified min and/or max.
    If min or max is None, that bound is not applied.
    """
    def __init__(self, min_value: float | None = None, max_value: float | None = None) -> None:
        self.min_value = min_value
        self.max_value = max_value

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return np.clip(X, self.min_value, self.max_value)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        # Clipping is not invertible; return X clipped to same bounds
        X = np.asarray(X)
        return np.clip(X, self.min_value, self.max_value)

    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class WinsorizerTransformer(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer that applies winsorization (clipping) based on quantiles.
    Clips each feature to the specified lower and upper quantiles.
    """
    def __init__(self, quantile_range: tuple[float, float] = (0.01, 0.99)) -> None:
        self.quantile_range = quantile_range

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        X = np.asarray(X)
        lower, upper = self.quantile_range
        self.lower_bounds_ = np.quantile(X, lower, axis=0)
        self.upper_bounds_ = np.quantile(X, upper, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return np.clip(X, self.lower_bounds_, self.upper_bounds_)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        # Inverse transform is not well-defined for winsorization; return X unchanged
        return np.asarray(X)
    
    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class SymlogTransformer(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer for symlog and symexp transformations.
    Symlog is defined as sign(x) * log(1 + abs(x)), and its inverse is sign(y) * (exp(abs(y)) - 1).
    This is used in DreamerV3 and similar RL algorithms for compressing large-magnitude values.
    """
    def __init__(self, eps: float = float(np.finfo(np.float32).eps)) -> None:
        self.eps = eps

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return np.sign(X) * np.log1p(np.abs(X) + self.eps)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        return np.sign(X) * (np.expm1(np.abs(X)) - self.eps)

    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


def _smooth_clip(x: np.ndarray, clip: float = 3.0) -> np.ndarray:
    """Smooth clipping: f(x) = x / sqrt(1 + (x/clip)^2) -> outputs in (-clip, clip)."""
    x = np.asarray(x, dtype=np.float64)
    s = x / clip
    return x / np.sqrt(1.0 + s * s)


def _smooth_clip_inv(y: np.ndarray, clip: float = 3.0, eps: float = 1e-6) -> np.ndarray:
    """Inverse of smooth clip: x = y / sqrt(1 - (y/clip)^2) for |y| < clip."""
    y = np.asarray(y, dtype=np.float64)
    lim = clip - eps
    y = np.clip(y, -lim, lim)
    s = y / clip
    return y / np.sqrt(1.0 - s * s)


class SmoothClipTransformer(BaseEstimator, TransformerMixin):
    """RealMLP-style smooth clipping: f(x) = x / sqrt(1 + (x/clip)^2).

    Smoothly bounds output to (-clip, clip) while preserving gradients.

    Reference: https://arxiv.org/abs/2407.04491
    """

    def __init__(self, clip: float = 3.0, eps: float = 1e-6) -> None:
        self.clip = float(clip)
        self.eps = float(eps)

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        X = check_array(X, copy=False, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        if self.clip <= 0:
            raise ValueError("clip must be > 0.")
        self.n_features_in_ = X.shape[1]
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ("is_fitted_", "n_features_in_"))
        X = check_array(X, copy=False, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}.")
        return _smooth_clip(X, clip=self.clip)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, ("is_fitted_", "n_features_in_"))
        X = check_array(X, copy=False, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        return _smooth_clip_inv(X, clip=self.clip, eps=self.eps)

    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class FeatureWiseJitter(BaseEstimator, TransformerMixin):
    """
    Randomly jitters each feature in each sample during training only.

    Jitter is applied exclusively via ``fit_transform`` (training time).
    Standalone ``transform`` calls (inference / test time) are deterministic
    pass-throughs so that the same input always produces the same output.

    For each feature j, jitter scale = scale_factor * (min positive gap of
    unique sorted values in feature j).  If a feature is constant, its jitter
    scale is 0.

    Parameters
    ----------
    scale_factor : float, default 0.5
        Multiplier applied to the per-feature smallest positive gap.
    distribution : {'uniform', 'normal'}, default 'uniform'
        Jitter distribution per feature:
          * 'uniform': noise ~ U(-scale_j, +scale_j)
          * 'normal' : noise ~ N(0, scale_j)
    random_state : int | np.random.Generator | None, default None
        Controls reproducibility.
    copy : bool, default True
        Whether to copy X before adding noise.
    min_gap_clip : float, default 1e-4
        Minimum value to clip the computed minimum gaps.
    max_jitter_ratio : float | None, default None
        If set, cap jitter_scale_ so it never exceeds this fraction of
        the feature range (max - min).  Prevents excessively large jitter
        on features with tiny min-gaps but large ranges.

    Attributes
    ----------
    min_gap_ : np.ndarray of shape (n_features,)
        Smallest positive difference per feature (0 for constant features).
    jitter_scale_ : np.ndarray of shape (n_features,)
        scale_factor * min_gap_, optionally capped by max_jitter_ratio.
    feature_range_ : np.ndarray of shape (n_features,)
        Per-feature range (max - min). Only set when max_jitter_ratio is not None.
    """

    def __init__(
        self,
        scale_factor: float = 0.5,
        distribution: str = "uniform",
        random_state: int | np.random.Generator | None = None,
        copy: bool = True,
        min_gap_clip: float = 1e-4,
        max_jitter_ratio: float | None = None,
    ) -> None:
        self.scale_factor = float(scale_factor)
        self.distribution = distribution
        self.random_state = random_state
        self.copy = bool(copy)
        self.min_gap_clip = float(min_gap_clip)
        self.max_jitter_ratio = max_jitter_ratio

        self._rng_ = np.random.Generator(np.random.PCG64(self.random_state))

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        X = check_array(X, copy=False, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        _, D = X.shape
        min_gap = np.zeros(D, dtype=np.float64)

        for j in range(D):
            u = np.unique(X[:, j])
            if u.size >= 2:
                d = np.diff(u)
                d = d[d > 0]
                min_gap[j] = d.min() if d.size else 0.0
            else:
                min_gap[j] = 0.0

        self.min_gap_ = min_gap.clip(min=self.min_gap_clip)
        jitter_scale = self.scale_factor * self.min_gap_

        if self.max_jitter_ratio is not None:
            self.feature_range_ = X.max(axis=0) - X.min(axis=0)
            safe_range = np.maximum(self.feature_range_, np.finfo(X.dtype).eps)
            ratio_cap = self.max_jitter_ratio * safe_range
            jitter_scale = np.minimum(jitter_scale, ratio_cap)

        self.jitter_scale_ = jitter_scale
        return self

    def _add_noise(self, X: np.ndarray) -> np.ndarray:
        """Add jitter noise to X (in-place). Only called during fit_transform."""
        N, D = X.shape
        scales = self.jitter_scale_[None, :]  # (1, D)
        if self.distribution == "uniform":
            noise = (self._rng_.random((N, D)) * 2.0 - 1.0) * scales
        elif self.distribution == "normal":
            noise = self._rng_.standard_normal((N, D)) * scales
        else:
            raise ValueError("distribution must be 'uniform' or 'normal'.")
        X += noise
        return X

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Deterministic pass-through (no noise at inference time)."""
        check_is_fitted(self, ("jitter_scale_",))
        X = check_array(X, copy=self.copy, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        return X

    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        """Fit and apply jitter noise (training time only)."""
        self.fit(X, y)
        X = check_array(X, copy=self.copy, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        return self._add_noise(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        X = check_array(X, copy=self.copy, dtype=FLOAT_DTYPES, ensure_all_finite=True)
        return X


# Return-based Scaling: Yet Another Normalisation Trick for Deep RL
# https://arxiv.org/abs/2105.05347
class ReturnScaledRewardTransformer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        return_std: float | np.ndarray,
        reward_scale: float = 1.0,
        reward_bias: float = 0.0,
        eps: float = float(np.finfo(np.float32).eps),
    ) -> None:
        self.return_std = return_std
        self.reward_scale = reward_scale
        self.reward_bias = reward_bias
        self.eps = eps

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        # No fitting necessary for tanh/arctanh
        self.is_fitted_ = True  # convention: trailing underscore
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        X = X / (self.return_std + self.eps)
        X = X * self.reward_scale + self.reward_bias
        return X

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        X = (X - self.reward_bias) / self.reward_scale
        X = X * (self.return_std + self.eps)
        return X

    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class QuantileReturnRewardTransformer(BaseEstimator, TransformerMixin):
    """Normalize per-step rewards by a quantile of episode returns.

    Drop-in replacement for ReturnScaledRewardTransformer that uses a high
    quantile (e.g., P99) of episode returns as the denominator instead of
    return_std.  This keeps the per-step reward/cost ratio mostly below 1,
    giving a graded cpa_term signal rather than the near-binary one produced
    when normalising by std (which is ~4–5× smaller than P99).

    ``fit`` must be called with **episode-level returns** (1-D array, one value
    per campaign/trajectory), NOT per-step rewards.  Per-step rewards would give
    the wrong statistic (~9× smaller), breaking the calibration.

    Usage in scale_transitions.py::

        episode_returns = (
            lf_train
            .group_by(campaign_keys)
            .agg(pl.col(REWARD_DENSE_COL).sum())
            ["reward_dense"].to_numpy()
        )
        reward_dense_scaler = QuantileReturnRewardTransformer(quantile_level=0.99)
        reward_dense_scaler.fit(episode_returns)

    Parameters
    ----------
    quantile_level : float
        Quantile of episode returns to use as the denominator (e.g., 0.99).
    eps : float
        Small constant added to the denominator to avoid division by zero.

    Attributes
    ----------
    return_quantile_ : float
        The computed quantile value, set during ``fit``.
    """

    def __init__(
        self,
        quantile_level: float = 0.99,
        eps: float = float(np.finfo(np.float32).eps),
    ) -> None:
        self.quantile_level = quantile_level
        self.eps = eps

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        # X must be episode-level returns (1-D), not per-step rewards
        returns = np.asarray(X).ravel()
        self.return_quantile_ = float(np.quantile(returns, self.quantile_level))
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "return_quantile_")
        return np.asarray(X) / (self.return_quantile_ + self.eps)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "return_quantile_")
        return np.asarray(X) * (self.return_quantile_ + self.eps)

    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class OrderPreservingColumnTransformer(BaseEstimator, TransformerMixin):
    """Wraps sklearn ColumnTransformer to preserve original column order.

    ColumnTransformer reorders columns: [transformed_cols, passthrough_cols].
    This wrapper restores the original column positions after transformation.
    Implements manual inverse_transform that works with any sklearn version.

    Parameters
    ----------
    transformers : list of (name, transformer, columns) tuples
        Same format as sklearn.compose.ColumnTransformer.
    remainder : {'drop', 'passthrough'}, default='passthrough'
        How to handle columns not specified in transformers.
    """

    def __init__(self, transformers: list, remainder: str = 'passthrough') -> None:
        self.transformers = transformers
        self.remainder = remainder

    def fit(self, X: np.ndarray, y: Any | None = None) -> Self:
        X = np.asarray(X)
        self.n_features_in_ = X.shape[1]
        self.ct_ = ColumnTransformer(transformers=self.transformers, remainder=self.remainder)
        self.ct_.fit(X, y)
        self.transformer_cols_: dict[str, list[int]] = {}
        output_indices: list[int] = []
        for name, trans, cols in self.transformers:
            cols_list = list(cols) if hasattr(cols, '__iter__') and not isinstance(cols, str) else [cols]
            self.transformer_cols_[name] = cols_list
            output_indices.extend(cols_list)
        if self.remainder == 'passthrough':
            all_transformed = set(output_indices)
            self.passthrough_cols_ = [i for i in range(self.n_features_in_) if i not in all_transformed]
            output_indices.extend(self.passthrough_cols_)
        else:
            self.passthrough_cols_ = []
        self.inverse_perm_ = np.argsort(output_indices)
        self.forward_perm_ = np.array(output_indices)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_transformed = self.ct_.transform(X)
        return X_transformed[:, self.inverse_perm_]

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]
        X_inv = np.zeros((n_samples, self.n_features_in_), dtype=np.float64)
        for name, trans, cols in self.transformers:
            cols_list = self.transformer_cols_[name]
            X_subset = X[:, cols_list]
            X_inv_subset = trans.inverse_transform(X_subset) if hasattr(trans, 'inverse_transform') else X_subset
            for local_idx, col_idx in enumerate(cols_list):
                X_inv[:, col_idx] = X_inv_subset[:, local_idx]
        for col_idx in self.passthrough_cols_:
            X_inv[:, col_idx] = X[:, col_idx]
        return X_inv

    def fit_transform(self, X: np.ndarray, y: Any | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)
