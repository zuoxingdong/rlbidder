import numpy as np
import torch

from rlbidder.constants import NUM_TICKS
from rlbidder.evaluation.history import StepwiseAuctionHistory
from rlbidder.state_universe.assembler import StateAssembler
from rlbidder.state_universe.config import DEFAULT_CONFIG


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


_ASSEMBLER = StateAssembler(config=DEFAULT_CONFIG)


def extract_state_features(
    adv_indices: np.ndarray,
    timeStepIndex: int,
    budget: np.ndarray,
    remaining_budget: np.ndarray,
    auction_history: StepwiseAuctionHistory,
    pValues: np.ndarray,
    total_ticks: int = NUM_TICKS,
) -> np.ndarray:
    """Extract state features for bidding agents.

    Args:
        adv_indices: Indices of advertisers handled by this agent.
        timeStepIndex: Current time step index.
        budget: Initial budget for each advertiser.
        remaining_budget: Remaining budget for each advertiser.
        auction_history: Historical auction data.
        pValues: P-values matrix with shape ``(num_pv, num_advertisers)``.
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
    ecpa = np.nan_to_num(auction_history.compute_realized_cpa(), nan=0.0, posinf=0.0, neginf=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cpa_compliance_ratio = np.divide(
            auction_history.agent_cpas, ecpa,
            out=np.zeros_like(ecpa, dtype=float),
            where=(ecpa > 0),
        )[adv_indices]

    history_dim = DEFAULT_CONFIG.history_dimension
    history_features = auction_history.get_state_features()[adv_indices].copy()

    if history_features.shape != (n, history_dim):
        raise ValueError(
            f"history_features must have shape ({n}, {history_dim}), "
            f"{history_features.shape=}"
        )

    # Override per_tick features with current-tick live values
    pvalue_per_tick_idx = DEFAULT_CONFIG.history_column_index("pvalue_per_tick")
    volume_per_tick_idx = DEFAULT_CONFIG.history_column_index("volume_per_tick")
    history_features[:, pvalue_per_tick_idx] = pValues.mean(axis=0)
    history_features[:, volume_per_tick_idx] = float(pValues.shape[0])

    return _ASSEMBLER.assemble(
        timeleft=timeleft,
        bgtleft=bgtleft,
        cpa_compliance_ratio=cpa_compliance_ratio,
        history_features=history_features,
    )
