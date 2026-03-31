"""config.py — Feature definitions, StateUniverseConfig, StateManifest, constants, helpers.

State dimension = 3 context features + N history columns. History columns derive from
base features × ops (each base declares which ops it participates in). All column
ordering derives from Feature definitions and their per-base ops.
"""

from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from rlbidder.state_universe.specs import StateSpec

# ============================================================================
# Feature dataclass
# ============================================================================


@dataclass(frozen=True, slots=True)
class Feature:
    """Single base feature definition (AuctionNet / GAVE style).

    Attributes:
        name: Base feature name used as prefix for ``{name}_{op}`` columns.
        raw_col: Raw DataFrame column name from AuctionNet data.
        ops: Which ops this base participates in; column order follows this tuple.
        log1p_scale: Divisor in log1p(x/log1p_scale) for TrendOp; e.g. 1e-3 for probs.
        prob_like: If True, bounded [0, 1]; affects scaler index grouping.
        aggregation: For level_all, level_last3 — "mean" (expanding/rolling mean) or "sum".
    """

    name: str
    raw_col: str
    ops: tuple[str, ...] = ()
    log1p_scale: float = 1.0
    prob_like: bool = False
    aggregation: Literal["mean", "sum"] = "mean"


AUCTIONNET_BASE_FEATURES: tuple[Feature, ...] = (
    Feature(name="bid", raw_col="bid_mean", ops=("level_all", "level_last3", "ema", "trend")),
    Feature(
        name="leastWinningCost",
        raw_col="leastWinningCost_mean",
        ops=("level_all", "level_last3", "ema", "trend"),
    ),
    Feature(
        name="pvalue",
        raw_col="pValue_mean",
        ops=("level_all", "level_last3", "current", "ema", "trend"),
        log1p_scale=1e-3,
        prob_like=True,
    ),
    Feature(
        name="conv_action",
        raw_col="conversionAction_mean",
        ops=("level_all", "level_last3", "ema", "trend"),
    ),
    Feature(
        name="xi",
        raw_col="xi_mean",
        ops=("level_all", "level_last3", "ema", "trend"),
    ),
    Feature(
        name="volume",
        raw_col="timeStepIndex_volume",
        aggregation="sum",
        ops=("current", "level_all", "level_last3"),
    ),
)

DEFAULT_BASE_FEATURES: tuple[Feature, ...] = AUCTIONNET_BASE_FEATURES

# ============================================================================
# Constants
# ============================================================================

CONTEXT_FEATURES: tuple[str, ...] = ("timeleft", "bgtleft")

LOG_EPS: float = 1e-10
NUM_TICKS: int = 48
EMA_ALPHA: float = 2.0 / 7.0


# ============================================================================
# Helpers
# ============================================================================


def compute_fingerprint(cols: tuple[str, ...] | list[str]) -> str:
    """SHA256-based fingerprint (first 16 hex chars) of column names."""
    return hashlib.sha256("\n".join(cols).encode()).hexdigest()[:16]


# ============================================================================
# StateUniverseConfig
# ============================================================================


@dataclass(eq=True, unsafe_hash=True)
class StateUniverseConfig:
    """State universe configuration with per-base op assignments.

    Derived attributes (``all_columns``, ``history_columns``, dimension counts,
    ``_history_col_to_idx``) are computed once via ``cached_property`` — safe
    because the inputs are immutable tuples.

    Not ``frozen`` so that ``cached_property`` can write to ``__dict__``.
    Treat as immutable — do not mutate fields after construction.
    """

    base_features: tuple[Feature, ...] = DEFAULT_BASE_FEATURES
    context_features: tuple[str, ...] = CONTEXT_FEATURES
    ema_alpha: float = EMA_ALPHA

    def base_names(self) -> tuple[str, ...]:
        return tuple(bf.name for bf in self.base_features)

    @functools.cached_property
    def all_columns(self) -> tuple[str, ...]:
        """Full state vector column names in canonical order.

        Order: context features, then for each base its declared ops.
        Computed once and cached.
        """
        cols: list[str] = list(self.context_features)
        for bf in self.base_features:
            for op in bf.ops:
                cols.append(f"{bf.name}_{op}")
        return tuple(cols)

    @functools.cached_property
    def history_columns(self) -> tuple[str, ...]:
        """Non-context columns (base×op features only). Computed once and cached."""
        ctx = set(self.context_features)
        return tuple(c for c in self.all_columns if c not in ctx)

    @functools.cached_property
    def _col_to_idx(self) -> dict[str, int]:
        """O(1) lookup dict for all_columns. Built once on first access."""
        return {col: i for i, col in enumerate(self.all_columns)}

    @functools.cached_property
    def _col_to_base_op(self) -> dict[str, tuple[str, str]]:
        """Map ``{base}_{op}`` column name to ``(base, op)`` pair. Built once."""
        return {
            f"{bf.name}_{op}": (bf.name, op)
            for bf in self.base_features
            for op in bf.ops
        }

    @functools.cached_property
    def _history_col_to_idx(self) -> dict[str, int]:
        """O(1) lookup dict for history_column_index. Built once on first access."""
        return {col: i for i, col in enumerate(self.history_columns)}

    @property
    def dimension(self) -> int:
        return len(self.all_columns)

    @property
    def history_dimension(self) -> int:
        return len(self.history_columns)

    def history_column_index(self, col_name: str) -> int:
        """Index of ``col_name`` within ``history_columns`` (0-based). O(1) lookup."""
        idx = self._history_col_to_idx.get(col_name)
        if idx is None:
            raise ValueError(
                f"'{col_name}' not in history_columns: {self.history_columns}"
            )
        return idx

    def fingerprint(self) -> str:
        return compute_fingerprint(self.all_columns)

    def save_pretrained(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "base_features": [
                {
                    "name": bf.name,
                    "raw_col": bf.raw_col,
                    "ops": list(bf.ops),
                    "log1p_scale": bf.log1p_scale,
                    "prob_like": bf.prob_like,
                    "aggregation": bf.aggregation,
                }
                for bf in self.base_features
            ],
            "context_features": list(self.context_features),
            "ema_alpha": self.ema_alpha,
        }
        with path.open("w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_pretrained(cls, path: str | Path) -> StateUniverseConfig:
        path = Path(path)
        with path.open() as f:
            data = json.load(f)
        bases = tuple(
            Feature(
                name=d["name"],
                raw_col=d["raw_col"],
                ops=tuple(d.get("ops", ())),
                log1p_scale=float(d.get("log1p_scale", 1.0)),
                prob_like=bool(d.get("prob_like", False)),
                aggregation=d.get("aggregation", "mean"),
            )
            for d in data["base_features"]
        )
        ctx = tuple(data.get("context_features", list(CONTEXT_FEATURES)))
        ema_alpha = float(data.get("ema_alpha", EMA_ALPHA))
        return cls(base_features=bases, context_features=ctx, ema_alpha=ema_alpha)


DEFAULT_CONFIG: StateUniverseConfig = StateUniverseConfig()

# Features never dropped during state-spec sampling.
# Must be a subset of DEFAULT_CONFIG.all_columns..
ALWAYS_INCLUDE_FEATURES: frozenset[str] = frozenset({
    *CONTEXT_FEATURES,
    "bid_level_last3",
    "pvalue_level_last3",
})


# ============================================================================
# StateFeatureBuilderConfig
# ============================================================================


def _default_base_to_raw() -> dict[str, str]:
    return {bf.name: bf.raw_col for bf in DEFAULT_CONFIG.base_features}


@dataclass(frozen=True, slots=True)
class StateFeatureBuilderConfig:
    """Configuration for the Polars/NumPy state feature builder."""

    group_cols: tuple[str, ...] = ("deliveryPeriodIndex", "advertiserNumber")
    order_col: str = "timeStepIndex"
    log_eps: float = LOG_EPS
    ema_alpha: float = EMA_ALPHA
    base_to_raw_col: dict[str, str] = field(default_factory=_default_base_to_raw)


# ============================================================================
# Feature index helpers
# ============================================================================


def get_feature_index(name: str, config: StateUniverseConfig | None = None) -> int:
    cfg = config or DEFAULT_CONFIG
    return cfg._col_to_idx[name]


def get_base_feature_indices(
    base: str, config: StateUniverseConfig | None = None,
) -> tuple[int, ...]:
    cfg = config or DEFAULT_CONFIG
    prefix = f"{base}_"
    return tuple(
        cfg._col_to_idx[col]
        for col in cfg.all_columns
        if col.startswith(prefix)
    )


def get_feature_indices(
    features: list[str] | tuple[str, ...],
    config: StateUniverseConfig | None = None,
) -> tuple[int, ...]:
    cfg = config or DEFAULT_CONFIG
    return tuple(cfg._col_to_idx[f] for f in features)


def get_feature_mask(
    features: list[str] | tuple[str, ...],
    config: StateUniverseConfig | None = None,
) -> tuple[int, ...]:
    cfg = config or DEFAULT_CONFIG
    feature_set = set(features)
    return tuple(1 if col in feature_set else 0 for col in cfg.all_columns)


def validate_features(
    features: list[str] | tuple[str, ...],
    config: StateUniverseConfig | None = None,
) -> list[str]:
    cfg = config or DEFAULT_CONFIG
    universe_set = set(cfg.all_columns)
    return [f for f in features if f not in universe_set]


# ============================================================================
# Scaler index groups
# ============================================================================


def get_scaler_index_groups(
    config: StateUniverseConfig | None = None,
) -> dict[str, list[int]]:
    """Return index groups for the state scaler pipeline.

    Each group maps to a scaler sub-pipeline in scale_transitions:
        TIME_BUDGET_INDICES: timeleft, bgtleft (clip [0,1])
        PROB_POSITIVE_INDICES: prob_like bases × history ops (logit pipeline)
        POSITIVE_NON_PROB_INDICES: non-prob history features (log1p pipeline)
        TREND_SIGNED_INDICES: *_trend columns (symlog pipeline)
    """
    cfg = config or DEFAULT_CONFIG
    cols = cfg.all_columns
    col_to_idx = {c: i for i, c in enumerate(cols)}

    time_budget = [col_to_idx["timeleft"], col_to_idx["bgtleft"]]
    context_indices = set(time_budget)

    # Build col -> base Feature lookup from authoritative Feature definitions
    prob_bases = {bf.name for bf in cfg.base_features if bf.prob_like}
    col_to_base: dict[str, str] = {}
    for bf in cfg.base_features:
        for op in bf.ops:
            col_to_base[f"{bf.name}_{op}"] = bf.name

    prob_positive: list[int] = []
    positive_non_prob: list[int] = []
    trend_signed: list[int] = []

    for i, col in enumerate(cols):
        if i in context_indices:
            continue

        base = col_to_base.get(col)
        if base is None:
            raise ValueError(
                f"Column '{col}' at index {i} is not a context feature "
                f"and does not match any base×op in the config"
            )

        if col.endswith("_trend"):
            trend_signed.append(i)
        elif base in prob_bases:
            prob_positive.append(i)
        else:
            positive_non_prob.append(i)

    return {
        "TIME_BUDGET_INDICES": time_budget,
        "PROB_POSITIVE_INDICES": sorted(prob_positive),
        "POSITIVE_NON_PROB_INDICES": sorted(positive_non_prob),
        "TREND_SIGNED_INDICES": sorted(trend_signed),
    }


# ============================================================================
# StateManifest
# ============================================================================


@dataclass(frozen=True, slots=True)
class StateManifest:
    """Provenance metadata for state universe artifacts."""

    universe_fingerprint: str
    spec_name: str
    spec_fingerprint: str
    spec_features: tuple[str, ...]
    state_dim: int
    active_dim: int
    history_feature_dim: int
    created_at: str

    @classmethod
    def from_config(
        cls,
        config: StateUniverseConfig,
        spec: StateSpec | None = None,
    ) -> StateManifest:
        if spec is not None:
            spec_name = spec.name
            spec_fingerprint = spec.fingerprint
            spec_features = spec.features
            active_dim = spec.active_dim
        else:
            spec_name = "__full_universe__"
            spec_fingerprint = config.fingerprint()
            spec_features = config.all_columns
            active_dim = config.dimension

        return cls(
            universe_fingerprint=config.fingerprint(),
            spec_name=spec_name,
            spec_fingerprint=spec_fingerprint,
            spec_features=spec_features,
            state_dim=config.dimension,
            active_dim=active_dim,
            history_feature_dim=config.history_dimension,
            created_at=datetime.now(timezone.utc).isoformat(),
        )

    def to_dict(self) -> dict:
        return {
            "universe_fingerprint": self.universe_fingerprint,
            "spec_name": self.spec_name,
            "spec_fingerprint": self.spec_fingerprint,
            "spec_features": list(self.spec_features),
            "state_dim": self.state_dim,
            "active_dim": self.active_dim,
            "history_feature_dim": self.history_feature_dim,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict) -> StateManifest:
        return cls(
            universe_fingerprint=d["universe_fingerprint"],
            spec_name=d["spec_name"],
            spec_fingerprint=d["spec_fingerprint"],
            spec_features=tuple(d["spec_features"]),
            state_dim=d["state_dim"],
            active_dim=d["active_dim"],
            history_feature_dim=d["history_feature_dim"],
            created_at=d["created_at"],
        )

    def validate_against(
        self,
        current: StateManifest,
        *,
        strict: bool = True,
    ) -> None:
        diffs: list[str] = []
        if self.universe_fingerprint != current.universe_fingerprint:
            diffs.append(
                f"universe_fingerprint: saved={self.universe_fingerprint}, "
                f"current={current.universe_fingerprint}"
            )
        if strict:
            if self.state_dim != current.state_dim:
                diffs.append(f"state_dim: saved={self.state_dim}, current={current.state_dim}")
            if self.spec_name != current.spec_name:
                diffs.append(f"spec_name: saved={self.spec_name}, current={current.spec_name}")
            if self.spec_fingerprint != current.spec_fingerprint:
                diffs.append(
                    f"spec_fingerprint: saved={self.spec_fingerprint}, "
                    f"current={current.spec_fingerprint}"
                )
        if diffs:
            raise ValueError(
                "StateManifest mismatch:\n  " + "\n  ".join(diffs)
            )


def get_manifest_from_scaler(scaler: object) -> StateManifest | None:
    raw = getattr(scaler, "state_manifest_", None)
    if raw is None:
        return None
    return StateManifest.from_dict(raw)
