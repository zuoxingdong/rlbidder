"""specs.py — StateSpec definition and registry.

StateSpec: named feature subset for model architectures. Features use naming
``{base}_{op}`` where op is one of current, level_all, level_last3, ema, trend.
Registry: register_spec, get_state_spec, list_state_specs, etc.
"""

from __future__ import annotations

from dataclasses import dataclass

from rlbidder.state_universe.config import (
    DEFAULT_CONFIG,
    StateUniverseConfig,
    compute_fingerprint,
    get_feature_indices,
    get_feature_mask,
    validate_features,
)


@dataclass(frozen=True, slots=True)
class StateSpec:
    """State spec — a named subset of the full state universe columns.

    Features are column names from config.all_columns (e.g. bid_level_all,
    pvalue_current, volume_level_last3).
    """

    name: str
    features: tuple[str, ...]
    description: str = ""

    def mask(self, config: StateUniverseConfig | None = None) -> tuple[int, ...]:
        """Binary mask over ``config.all_columns``."""
        return get_feature_mask(self.features, config or DEFAULT_CONFIG)

    def indices_in(self, config: StateUniverseConfig | None = None) -> tuple[int, ...]:
        """Indices of spec features in the full state vector (spec feature order)."""
        return get_feature_indices(self.features, config or DEFAULT_CONFIG)

    @property
    def fingerprint(self) -> str:
        return compute_fingerprint(self.features)

    @property
    def active_dim(self) -> int:
        return len(self.features)

    def builder_features(self, config: StateUniverseConfig | None = None) -> tuple[str, ...]:
        """Non-context feature names required by the builder for this spec."""
        cfg = config or DEFAULT_CONFIG
        ctx = frozenset(cfg.context_features)
        return tuple(f for f in self.features if f not in ctx)

    def validate(self, config: StateUniverseConfig | None = None) -> None:
        cfg = config or DEFAULT_CONFIG
        unknown = validate_features(self.features, cfg)
        if unknown:
            raise ValueError(f"StateSpec '{self.name}' contains unknown features: {unknown}")


# ============================================================================
# Registry
# ============================================================================

_SPECS: dict[str, StateSpec] = {}


def register_spec(
    spec: StateSpec,
    config: StateUniverseConfig | None = None,
) -> StateSpec:
    cfg = config or DEFAULT_CONFIG
    spec.validate(cfg)
    _SPECS[spec.name] = spec
    return spec


def get_state_spec(name: str) -> StateSpec:
    if name not in _SPECS:
        raise ValueError(f"Unknown state spec '{name}'. Available: {list(_SPECS.keys())}")
    return _SPECS[name]


def list_state_specs() -> list[str]:
    return list(_SPECS.keys())


def state_spec_from_checkpoint(
    saved_spec: dict,
    config: StateUniverseConfig | None = None,
) -> StateSpec:
    cfg = config or DEFAULT_CONFIG
    indices = saved_spec.get("indices")
    name = saved_spec.get("name", "checkpoint")
    if indices is not None:
        features = tuple(cfg.all_columns[i] for i in indices)
        return StateSpec(name=name, features=features, description=f"From checkpoint ({len(features)} features)")
    if name:
        return get_state_spec(name)
    raise ValueError("state_spec_from_checkpoint: need 'indices' or 'name' in saved_spec")


def resolve_state_spec(
    name: str,
    indices: tuple[int, ...] | None = None,
    config: StateUniverseConfig | None = None,
) -> StateSpec:
    if name in _SPECS:
        return _SPECS[name]
    if indices is not None:
        cfg = config or DEFAULT_CONFIG
        features = tuple(cfg.all_columns[i] for i in indices)
        return StateSpec(name=name, features=features, description=f"Dynamic spec ({len(features)} features)")
    raise ValueError(f"Unknown state spec '{name}'. Available: {list(_SPECS.keys())}")


# ============================================================================
# Built-in AuctionNet specs
# ============================================================================

SPEC_AUCTIONNET_16 = register_spec(
    StateSpec(
        name="auctionnet_16",
        features=(
            # Context (2)
            "timeleft",                    # (T-1-t)/(T-1)
            "bgtleft",                     # remaining_budget / budget
            # bid (2): expanding mean, rolling-3 mean
            "bid_level_all",               # avg_bid_all
            "bid_level_last3",             # avg_bid_last_3
            # leastWinningCost (2): expanding mean, rolling-3 mean
            "leastWinningCost_level_all",  # avg_leastWinningCost_all
            "leastWinningCost_level_last3",  # avg_leastWinningCost_last_3
            # pvalue (3): expanding mean, rolling-3 mean, current-tick raw
            "pvalue_level_all",            # avg_pValue_all
            "pvalue_level_last3",          # avg_pValue_last_3
            "pvalue_current",              # pValue_mean (current tick)
            # conv_action (2): expanding mean, rolling-3 mean
            "conv_action_level_all",       # avg_conversionAction_all
            "conv_action_level_last3",     # avg_conversionAction_last_3
            # xi (2): expanding mean, rolling-3 mean
            "xi_level_all",                # avg_xi_all
            "xi_level_last3",              # avg_xi_last_3
            # volume (3): current-tick count, rolling-3 sum, cumulative sum
            "volume_current",              # timeStepIndex_volume (current tick)
            "volume_level_last3",          # last_3_timeStepIndexs_volume (sum via aggregation)
            "volume_level_all",            # historical_volume (sum via aggregation)
        ),
        description="Default 16-dim AuctionNet state — 2 context + 14 history features.",
    )
)

SPEC_AUCTIONNET_26 = register_spec(
    StateSpec(
        name="auctionnet_26",
        features=DEFAULT_CONFIG.all_columns,
        description="Full 26-dim AuctionNet state — classic 16 + EMA/trend for 5 bases.",
    )
)

SPEC_AUCTIONNET_MINIMAL = register_spec(
    StateSpec(
        name="auctionnet_minimal",
        features=(
            "timeleft",
            "bgtleft",
            "bid_level_last3",
            "pvalue_level_last3",
            "volume_current",
        ),
        description="Minimal 5-dim regression baseline.",
    )
)

__all__ = [
    "SPEC_AUCTIONNET_16",
    "SPEC_AUCTIONNET_26",
    "SPEC_AUCTIONNET_MINIMAL",
    "StateSpec",
    "get_state_spec",
    "list_state_specs",
    "register_spec",
    "resolve_state_spec",
    "state_spec_from_checkpoint",
]
