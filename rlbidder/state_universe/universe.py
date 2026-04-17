"""universe.py — Single StateUniverse class for state assembly and model-ready processing.

StateUniverse consolidates StateAssembler and StateProcessor into one nn.Module.
When spec is None, only assemble() is supported (e.g. for models/utils.py).
When spec is set, full assemble + process_training + process_inference.
"""

from __future__ import annotations

import logging
import warnings
from typing import Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn as nn

from rlbidder.state_universe.config import (
    DEFAULT_CONFIG,
    StateManifest,
    StateUniverseConfig,
    get_manifest_from_scaler,
)
from rlbidder.state_universe.specs import StateSpec


@runtime_checkable
class StateScaler(Protocol):
    """Protocol for state scalers (e.g. sklearn TransformerMixin)."""

    def transform(self, X: np.ndarray) -> np.ndarray: ...

logger = logging.getLogger(__name__)


class StateUniverse(nn.Module):
    """Single source of truth for state assembly and model-ready processing.

    When spec is None: assembly-only mode (full-dim state). process_* raise.
    When spec is set: full functionality including slice/scale for training and inference.
    """

    def __init__(
        self,
        spec: StateSpec | None = None,
        *,
        config: StateUniverseConfig | None = None,
    ) -> None:
        super().__init__()
        self._config = config or DEFAULT_CONFIG
        self._spec = spec
        self._state_dim = self._config.dimension
        self._num_context = len(self._config.context_features)
        self._history_dim = self._config.history_dimension
        self._universe_fingerprint = self._config.fingerprint()
        self._ctx_idx = {name: i for i, name in enumerate(self._config.context_features)}
        self._scaler: StateScaler | None = None

        if spec is not None:
            spec_indices = torch.tensor(spec.indices_in(self._config), dtype=torch.long)
            self.register_buffer("_spec_indices", spec_indices)
        else:
            self._spec_indices: torch.Tensor | None = None  # assembly-only

    @property
    def config(self) -> StateUniverseConfig:
        return self._config

    @property
    def spec(self) -> StateSpec | None:
        return self._spec

    @property
    def state_dim(self) -> int:
        return self._state_dim

    @property
    def num_context_features(self) -> int:
        return self._num_context

    @property
    def history_feature_dim(self) -> int:
        return self._history_dim

    @property
    def active_dim(self) -> int:
        if self._spec_indices is None:
            raise RuntimeError(
                "active_dim not defined for assembly-only StateUniverse (spec=None)"
            )
        return int(self._spec_indices.shape[0])

    @property
    def state_spec(self) -> StateSpec:
        if self._spec is None:
            raise RuntimeError("state_spec not available when spec=None")
        return self._spec

    def assemble(
        self,
        *,
        timeleft: np.ndarray,
        bgtleft: np.ndarray,
        history_features: np.ndarray,
    ) -> np.ndarray:
        """Assemble the full raw state vector from context + history features.

        Args:
            timeleft: Normalized time remaining, shape (N,).
            bgtleft: Budget remaining ratio, shape (N,).
            history_features: Pre-computed history features, shape (N, history_feature_dim).

        Returns:
            Full raw state vector of shape (N, state_dim).
        """
        n = timeleft.shape[0]
        if bgtleft.shape != (n,):
            raise ValueError(f"bgtleft shape {bgtleft.shape} != expected ({n},)")
        expected_hist = (n, self._history_dim)
        if history_features.shape != expected_hist:
            raise ValueError(
                f"history_features shape {history_features.shape} != expected {expected_hist}"
            )

        state = np.empty((n, self._state_dim), dtype=np.float32)
        state[:, self._ctx_idx["timeleft"]] = timeleft
        state[:, self._ctx_idx["bgtleft"]] = bgtleft
        state[:, self._num_context:] = history_features
        return state

    def process_training(self, full_scaled_states: torch.Tensor) -> torch.Tensor:
        """Training path: full already-scaled tensor -> slice to spec.

        Returns spec_features tensor directly (no ProcessedState wrapper).
        """
        if self._spec_indices is None:
            raise RuntimeError(
                "process_training requires a spec. Use StateUniverse(spec=...) for processing."
            )
        return full_scaled_states[..., self._spec_indices]

    def process_inference(
        self,
        raw_state: np.ndarray,
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Inference path: raw numpy (full dim) -> scale -> slice -> tensor.

        Returns spec_features tensor directly (no ProcessedState wrapper).
        """
        if self._spec_indices is None:
            raise RuntimeError(
                "process_inference requires a spec. Use StateUniverse(spec=...) for processing."
            )
        scaler = self._require_scaler()
        dev = device or self._spec_indices.device

        last_dim = raw_state.shape[-1]
        if last_dim != self._state_dim:
            raise ValueError(
                f"process_inference requires full state_universe dimension "
                f"(got {last_dim}, expected {self._state_dim})."
            )

        orig_shape = raw_state.shape
        flat = raw_state.reshape(-1, self._state_dim)
        scaled_flat = scaler.transform(flat)
        scaled = scaled_flat.reshape(orig_shape)

        scaled_t = torch.as_tensor(scaled, dtype=torch.float32, device=dev)
        return scaled_t[..., self._spec_indices]

    def attach_scaler(
        self,
        scaler: StateScaler,
        *,
        config: StateUniverseConfig | None = None,
    ) -> None:
        saved_manifest = get_manifest_from_scaler(scaler)
        if saved_manifest is not None:
            cfg = config or self._config
            current_manifest = StateManifest.from_config(cfg)
            saved_manifest.validate_against(current_manifest, strict=False)
            logger.info(
                "Scaler manifest validated OK (universe_fp=%s, state_dim=%d)",
                saved_manifest.universe_fingerprint,
                saved_manifest.state_dim,
            )
        else:
            logger.debug("Scaler has no embedded state_manifest_")
        self._scaler = scaler

    def _require_scaler(self) -> StateScaler:
        if self._scaler is None:
            raise RuntimeError("State scaler not attached. Call attach_scaler() first.")
        return self._scaler

    def get_metadata(self, *, config: StateUniverseConfig | None = None) -> dict:
        if self._spec is None:
            raise RuntimeError(
                "get_metadata requires a spec. Use StateUniverse(spec=...) for checkpointing."
            )
        cfg = config or self._config
        manifest = StateManifest.from_config(cfg, self._spec)
        return {
            "spec_name": self._spec.name,
            "spec_features": self._spec.features,
            "indices": tuple(self._spec_indices.cpu().tolist()),  # type: ignore[union-attr]
            "fingerprint": self._spec.fingerprint,
            "universe_fingerprint": self._universe_fingerprint,
            "active_dim": self.active_dim,
            "state_manifest": manifest.to_dict(),
        }

    @classmethod
    def from_metadata(
        cls,
        meta: dict,
        *,
        config: StateUniverseConfig | None = None,
        skip_manifest_validation: bool = False,
    ) -> StateUniverse:
        cfg = config or DEFAULT_CONFIG

        saved_manifest_dict = meta.get("state_manifest")
        if saved_manifest_dict is not None and not skip_manifest_validation:
            saved_manifest = StateManifest.from_dict(saved_manifest_dict)
            features = tuple(meta["spec_features"])
            current_spec = StateSpec(
                name=meta.get("spec_name", "checkpoint"), features=features
            )
            current_manifest = StateManifest.from_config(cfg, current_spec)
            saved_manifest.validate_against(current_manifest)
        else:
            current_fp = cfg.fingerprint()
            saved_fp = meta.get("universe_fingerprint")
            if saved_fp and saved_fp != current_fp:
                warnings.warn(
                    f"State universe fingerprint mismatch: checkpoint={saved_fp}, "
                    f"current={current_fp}",
                    stacklevel=2,
                )
            elif not saved_fp:
                logger.warning(
                    "Loading StateUniverse from checkpoint without manifest "
                    "validation: no universe_fingerprint in metadata"
                )

        features = tuple(meta["spec_features"])
        spec = StateSpec(
            name=meta.get("spec_name", "checkpoint"),
            features=features,
            description=f"From checkpoint ({len(features)} features)",
        )
        return cls(spec, config=cfg)


__all__ = ["StateScaler", "StateUniverse"]
