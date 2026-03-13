"""processor.py — Centralized state transformation.

``StateProcessor`` is the single source of truth for all state
scatter / scale / slice operations.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from rlbidder.state_universe.config import (
    DEFAULT_CONFIG,
    StateManifest,
    StateUniverseConfig,
    get_feature_indices,
    get_manifest_from_scaler,
)
from rlbidder.state_universe.specs import StateSpec

logger = logging.getLogger(__name__)

_FOURIER_FEATURE_NAMES: tuple[str, ...] = ("timeleft", "bgtleft")


@dataclass(frozen=True, slots=True)
class ProcessedState:
    """Pre-processed state tensors ready for model consumption."""

    spec_features: torch.Tensor
    fourier_features: torch.Tensor | None


class StateProcessor(nn.Module):
    """Single source of truth for state scatter / scale / slice.

    Exposes ``process_training`` (already-scaled) and ``process_inference``
    (raw numpy) that return a ``ProcessedState``.
    """

    def __init__(
        self,
        state_spec: StateSpec,
        *,
        enable_fourier: bool = False,
        config: StateUniverseConfig | None = None,
    ) -> None:
        super().__init__()
        cfg = config or DEFAULT_CONFIG
        self._state_dim = cfg.dimension
        self._spec_name = state_spec.name
        self._spec_features = state_spec.features
        self._universe_fingerprint = cfg.fingerprint()

        spec_indices = torch.tensor(state_spec.indices_in(cfg), dtype=torch.long)
        self.register_buffer("_spec_indices", spec_indices)

        if enable_fourier:
            fourier_indices = torch.tensor(
                get_feature_indices(_FOURIER_FEATURE_NAMES, cfg), dtype=torch.long,
            )
            self.register_buffer("_fourier_indices", fourier_indices)
        else:
            self._fourier_indices: torch.Tensor | None = None

        self._scaler: object | None = None

    @property
    def active_dim(self) -> int:
        return int(self._spec_indices.shape[0])

    @property
    def state_dim(self) -> int:
        return self._state_dim

    @property
    def state_spec(self) -> StateSpec:
        return StateSpec(name=self._spec_name, features=self._spec_features)

    def attach_scaler(
        self,
        scaler: object,
        *,
        config: StateUniverseConfig | None = None,
    ) -> None:
        saved_manifest = get_manifest_from_scaler(scaler)
        if saved_manifest is not None:
            cfg = config or DEFAULT_CONFIG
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

    def _require_scaler(self) -> object:
        if self._scaler is None:
            raise RuntimeError(
                "State scaler not attached. Call attach_scaler() first."
            )
        return self._scaler

    def process_training(self, full_scaled_states: torch.Tensor) -> ProcessedState:
        """Training path: full already-scaled tensor -> sliced."""
        return ProcessedState(
            spec_features=full_scaled_states[..., self._spec_indices],
            fourier_features=(
                full_scaled_states[..., self._fourier_indices]
                if self._fourier_indices is not None
                else None
            ),
        )

    def process_inference(
        self,
        raw_state: np.ndarray,
        *,
        device: torch.device | None = None,
    ) -> ProcessedState:
        """Inference path: raw numpy (full dim) -> scale -> slice -> tensor."""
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
        scaled_flat = scaler.transform(flat)  # type: ignore[union-attr]
        scaled = scaled_flat.reshape(orig_shape)

        scaled_t = torch.as_tensor(scaled, dtype=torch.float32, device=dev)
        return ProcessedState(
            spec_features=scaled_t[..., self._spec_indices],
            fourier_features=(
                scaled_t[..., self._fourier_indices]
                if self._fourier_indices is not None
                else None
            ),
        )

    def get_metadata(self, *, config: StateUniverseConfig | None = None) -> dict:
        cfg = config or DEFAULT_CONFIG
        manifest = StateManifest.from_config(cfg, self.state_spec)
        return {
            "spec_name": self._spec_name,
            "spec_features": self._spec_features,
            "indices": tuple(self._spec_indices.cpu().tolist()),
            "fingerprint": self.state_spec.fingerprint,
            "universe_fingerprint": self._universe_fingerprint,
            "active_dim": self.active_dim,
            "state_manifest": manifest.to_dict(),
        }

    @classmethod
    def from_metadata(
        cls,
        meta: dict,
        *,
        enable_fourier: bool = False,
        config: StateUniverseConfig | None = None,
        skip_manifest_validation: bool = False,
    ) -> StateProcessor:
        cfg = config or DEFAULT_CONFIG

        saved_manifest_dict = meta.get("state_manifest")
        if saved_manifest_dict is not None and not skip_manifest_validation:
            saved_manifest = StateManifest.from_dict(saved_manifest_dict)
            features = tuple(meta["spec_features"])
            current_spec = StateSpec(name=meta.get("spec_name", "checkpoint"), features=features)
            current_manifest = StateManifest.from_config(cfg, current_spec)
            saved_manifest.validate_against(current_manifest)
        else:
            current_fp = cfg.fingerprint()
            saved_fp = meta.get("universe_fingerprint")
            if saved_fp and saved_fp != current_fp:
                warnings.warn(
                    f"State universe fingerprint mismatch: checkpoint={saved_fp}, current={current_fp}",
                    stacklevel=2,
                )

        features = tuple(meta["spec_features"])
        spec = StateSpec(
            name=meta.get("spec_name", "checkpoint"),
            features=features,
            description=f"From checkpoint ({len(features)} features)",
        )
        return cls(spec, enable_fourier=enable_fourier, config=cfg)
