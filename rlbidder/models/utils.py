import numpy as np
import torch

from rlbidder.constants import NUM_TICKS
from rlbidder.evaluation.history import StepwiseAuctionHistory
from rlbidder.state_universe.config import DEFAULT_CONFIG
from rlbidder.state_universe.universe import StateUniverse


def masked_mean(
    mask: torch.Tensor,
    value: torch.Tensor,
    dim: int | None = None,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Compute the mean of *value* along *dim*, ignoring positions where *mask* is False."""
    mask = mask.expand(*value.shape)
    return torch.sum(mask * value, dim=dim) / (eps + torch.sum(mask, dim=dim))


def grad_total_norm(
    loss: torch.Tensor,
    params: list[torch.nn.Parameter] | tuple[torch.nn.Parameter, ...],
    p: float = 2.0,
) -> torch.Tensor:
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    grads = [g.detach() for g in grads if g is not None]
    return torch.nn.utils.get_total_norm(grads, norm_type=p, foreach=True)


def extract_state_features(
    adv_indices: np.ndarray,
    timeStepIndex: int,
    budget: np.ndarray,
    remaining_budget: np.ndarray,
    auction_history: StepwiseAuctionHistory,
    pValues: np.ndarray,
    *,
    state_universe: StateUniverse,
    total_ticks: int = NUM_TICKS,
) -> np.ndarray:
    """Extract state features for bidding agents.

    Uses the model's StateUniverse for assembly. Pass ``model.state_universe``
    so a single StateUniverse instance handles both assembly and processing.

    Args:
        adv_indices: Indices of advertisers handled by this agent.
        timeStepIndex: Current time step index.
        budget: Initial budget for each advertiser.
        remaining_budget: Remaining budget for each advertiser.
        auction_history: Historical auction data.
        pValues: P-values matrix with shape ``(num_pv, num_advertisers)``.
        state_universe: StateUniverse for assembly (typically ``model.state_universe``).
        total_ticks: Total number of time steps (default: 48).

    Returns:
        State features matrix with shape ``(num_advertisers, config.dimension)``.
    """
    if not isinstance(adv_indices, np.ndarray) or adv_indices.ndim != 1:
        raise ValueError("adv_indices must be a 1D numpy array")
    if not isinstance(budget, np.ndarray) or budget.shape != adv_indices.shape:
        raise ValueError(f"budget must be a 1D numpy array with same shape as adv_indices, got {budget.shape}")
    if not isinstance(remaining_budget, np.ndarray) or remaining_budget.shape != adv_indices.shape:
        raise ValueError("remaining_budget must be a 1D numpy array with same shape as adv_indices")
    if not isinstance(pValues, np.ndarray) or pValues.shape[1] != len(adv_indices):
        raise ValueError("pValues must be a 2D numpy array with same number of columns as adv_indices length")
    if total_ticks <= 0:
        raise ValueError("total_ticks must be positive")
    if timeStepIndex < 0 or timeStepIndex >= total_ticks:
        raise ValueError(f"timeStepIndex must be in range [0, {total_ticks})")

    n = len(adv_indices)

    # Context features
    timeleft = np.full(n, float(total_ticks - 1 - timeStepIndex) / (total_ticks - 1))
    bgtleft = np.divide(
        remaining_budget, budget,
        out=np.zeros_like(remaining_budget, dtype=float),
        where=(budget > 0),
    )

    history_dim = DEFAULT_CONFIG.history_dimension
    history_features = auction_history.get_state_features()[adv_indices].copy()

    if history_features.shape != (n, history_dim):
        raise ValueError(
            f"history_features must have shape ({n}, {history_dim}), "
            f"{history_features.shape=}"
        )

    # Override current features with current-tick live values
    pvalue_current_idx = DEFAULT_CONFIG.history_column_index("pvalue_current")
    volume_current_idx = DEFAULT_CONFIG.history_column_index("volume_current")
    history_features[:, pvalue_current_idx] = pValues.mean(axis=0)
    history_features[:, volume_current_idx] = float(pValues.shape[0])

    return state_universe.assemble(
        timeleft=timeleft,
        bgtleft=bgtleft,
        history_features=history_features,
    )
