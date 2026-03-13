"""assembler.py — Single source of truth for raw state vector construction.

``StateAssembler`` concatenates context scalars with pre-computed history
features into a full state numpy array.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rlbidder.state_universe.config import DEFAULT_CONFIG, StateUniverseConfig


@dataclass(frozen=True, slots=True)
class StateAssembler:
    """Assembles the full raw state vector from context + history features.

    Always produces ``(N, config.dimension)`` output in canonical column order.
    """

    config: StateUniverseConfig = field(default_factory=lambda: DEFAULT_CONFIG)

    @property
    def state_dim(self) -> int:
        return self.config.dimension

    @property
    def num_context_features(self) -> int:
        return len(self.config.context_features)

    @property
    def history_feature_dim(self) -> int:
        return self.state_dim - self.num_context_features

    def assemble(
        self,
        *,
        timeleft: np.ndarray,
        bgtleft: np.ndarray,
        cpa_compliance_ratio: np.ndarray,
        history_features: np.ndarray,
    ) -> np.ndarray:
        """Assemble the full raw state vector.

        Args:
            timeleft: Normalized time remaining, shape ``(N,)``.
            bgtleft: Budget remaining ratio, shape ``(N,)``.
            cpa_compliance_ratio: CPA target / realized CPA, shape ``(N,)``.
            history_features: Pre-computed history features, shape
                ``(N, history_feature_dim)``.

        Returns:
            Full raw state vector of shape ``(N, state_dim)``.
        """
        n = timeleft.shape[0]

        if bgtleft.shape != (n,):
            raise ValueError(f"bgtleft shape {bgtleft.shape} != expected ({n},)")
        if cpa_compliance_ratio.shape != (n,):
            raise ValueError(f"cpa_compliance_ratio shape {cpa_compliance_ratio.shape} != expected ({n},)")

        expected_hist = (n, self.history_feature_dim)
        if history_features.shape != expected_hist:
            raise ValueError(
                f"history_features shape {history_features.shape} != expected {expected_hist}"
            )

        ctx_idx = {name: i for i, name in enumerate(self.config.context_features)}
        state = np.empty((n, self.state_dim), dtype=np.float32)
        state[:, ctx_idx["timeleft"]] = timeleft
        state[:, ctx_idx["bgtleft"]] = bgtleft
        state[:, ctx_idx["cpa_compliance_ratio"]] = cpa_compliance_ratio
        state[:, self.num_context_features:] = history_features
        return state


__all__ = ["StateAssembler"]
