"""config.py — StateUniverseConfig, StateManifest, constants, StateFeatureBuilderConfig, helpers.

All column ordering derives from feature_registry base definitions and their per-base ops.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rlbidder.state_universe.specs import StateSpec

from rlbidder.state_universe.feature_registry import BaseFeatureDef, DEFAULT_BASE_FEATURES

# ============================================================================
# Constants
# ============================================================================

CONTEXT_FEATURES: tuple[str, ...] = ("timeleft", "bgtleft", "cpa_compliance_ratio")

LOG_EPS: float = 1e-10
NUM_TICKS: int = 48
EMA_ALPHA: float = 2.0 / 7.0


# ============================================================================
# Helpers
# ============================================================================


def _compute_fingerprint(cols: tuple[str, ...] | list[str]) -> str:
    return hashlib.sha256("\n".join(cols).encode()).hexdigest()[:16]


def compute_fingerprint(cols: tuple[str, ...] | list[str]) -> str:
    return _compute_fingerprint(cols)


# ============================================================================
# StateUniverseConfig
# ============================================================================


@dataclass(frozen=True, slots=True)
class StateUniverseConfig:
    """State universe configuration with per-base op assignments."""

    base_features: tuple[BaseFeatureDef, ...] = DEFAULT_BASE_FEATURES
    context_features: tuple[str, ...] = CONTEXT_FEATURES
    ema_alpha: float = EMA_ALPHA

    def base_names(self) -> tuple[str, ...]:
        return tuple(bf.name for bf in self.base_features)

    @property
    def all_columns(self) -> tuple[str, ...]:
        """Full state vector column names in canonical order.

        Order: context features, then for each base its declared ops.
        """
        cols: list[str] = list(self.context_features)
        for bf in self.base_features:
            for op in bf.ops:
                cols.append(f"{bf.name}_{op}")
        return tuple(cols)

    @property
    def history_columns(self) -> tuple[str, ...]:
        """Non-context columns (base×op features only)."""
        ctx = set(self.context_features)
        return tuple(c for c in self.all_columns if c not in ctx)

    @property
    def dimension(self) -> int:
        return len(self.all_columns)

    @property
    def history_dimension(self) -> int:
        return len(self.history_columns)

    def history_column_index(self, col_name: str) -> int:
        """Index of ``col_name`` within ``history_columns`` (0-based)."""
        try:
            return self.history_columns.index(col_name)
        except ValueError:
            raise ValueError(
                f"'{col_name}' not in history_columns: {self.history_columns}"
            ) from None

    def fingerprint(self) -> str:
        return _compute_fingerprint(self.all_columns)

    def save_pretrained(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "base_features": [
                {
                    "name": bf.name,
                    "raw_col": bf.raw_col,
                    "ops": list(bf.ops),
                    "scale": bf.scale,
                    "prob_like": bf.prob_like,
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
            BaseFeatureDef(
                name=d["name"],
                raw_col=d["raw_col"],
                ops=tuple(d.get("ops", ())),
                scale=float(d.get("scale", 1.0)),
                prob_like=bool(d.get("prob_like", False)),
            )
            for d in data["base_features"]
        )
        ctx = tuple(data.get("context_features", list(CONTEXT_FEATURES)))
        ema_alpha = float(data.get("ema_alpha", EMA_ALPHA))
        return cls(base_features=bases, context_features=ctx, ema_alpha=ema_alpha)


DEFAULT_CONFIG: StateUniverseConfig = StateUniverseConfig()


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
    return cfg.all_columns.index(name)


def get_base_feature_indices(
    base: str, config: StateUniverseConfig | None = None,
) -> tuple[int, ...]:
    cfg = config or DEFAULT_CONFIG
    prefix = f"{base}_"
    return tuple(i for i, col in enumerate(cfg.all_columns) if col.startswith(prefix))


def get_feature_indices(
    features: list[str] | tuple[str, ...],
    config: StateUniverseConfig | None = None,
) -> tuple[int, ...]:
    cfg = config or DEFAULT_CONFIG
    col_to_idx = {col: i for i, col in enumerate(cfg.all_columns)}
    return tuple(col_to_idx[f] for f in features)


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

    Groups:
        TIME_BUDGET_INDICES: timeleft, bgtleft (clip [0,1])
        CPA_COMPLIANCE_RATIO_INDEX: cpa_compliance_ratio (positive pipeline)
        PROB_POSITIVE_INDICES: prob_like bases × non-sum/non-trend ops (prob pipeline)
        POSITIVE_NON_PROB_INDICES: everything else (positive pipeline)
        TREND_SIGNED_INDICES: *_trend columns (signed pipeline) — empty for default config
    """
    cfg = config or DEFAULT_CONFIG
    cols = cfg.all_columns
    col_to_idx = {c: i for i, c in enumerate(cols)}

    time_budget = [col_to_idx["timeleft"], col_to_idx["bgtleft"]]
    cpa_ratio = [col_to_idx["cpa_compliance_ratio"]]

    prob_bases = {bf.name for bf in cfg.base_features if bf.prob_like}
    prob_positive: list[int] = []
    positive_non_prob: list[int] = []
    trend_signed: list[int] = []
    assigned = set(time_budget) | set(cpa_ratio)

    for i, col in enumerate(cols):
        if i in assigned:
            continue
        if col.endswith("_trend"):
            trend_signed.append(i)
            continue
        base_name = col.rsplit("_", 1)[0] if "_" in col else col
        for bf in cfg.base_features:
            if col.startswith(f"{bf.name}_"):
                base_name = bf.name
                break
        if base_name in prob_bases:
            prob_positive.append(i)
        else:
            positive_non_prob.append(i)

    return {
        "TIME_BUDGET_INDICES": time_budget,
        "CPA_COMPLIANCE_RATIO_INDEX": cpa_ratio,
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
