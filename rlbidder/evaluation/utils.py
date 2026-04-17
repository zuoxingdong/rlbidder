import numpy as np
import polars as pl

from rlbidder.evaluation.history import compute_terminal_pacing_penalty


def evaluate_score_with_constraint_penalty(
    value: np.ndarray,
    estimated_constraint: np.ndarray,
    target_constraint: np.ndarray,
    beta: float = 2,
) -> np.ndarray:
    """
    Calculates a penalized score by applying a constraint-based penalty to the input value.

    This function is typically used to adjust metrics such as conversions or clicks by penalizing
    the score when an estimated constraint (e.g., cost per acquisition) exceeds a specified target.
    The penalty is computed as a power function of the ratio between the target and estimated constraints,
    allowing for flexible control over penalty strength.

    Args:
        value (np.ndarray): The original score to be penalized (e.g., total conversions or clicks), shape (num_advertisers,).
        estimated_constraint (np.ndarray): The observed or estimated value of the constraint (e.g., actual CPA), shape (num_advertisers,).
        target_constraint (np.ndarray): The desired upper bound for the constraint (e.g., target CPA), shape (num_advertisers,).
        beta (float, optional): Exponent controlling the severity of the penalty when the constraint is exceeded. Defaults to 2.

    Returns:
        np.ndarray: The penalized score for each advertiser. If the estimated constraint exceeds the target, the score is reduced
        according to the penalty formula; otherwise, the original value is returned.
    """
    penalty = np.ones_like(value, dtype=float)
    mask = estimated_constraint > target_constraint
    coef = np.zeros_like(value, dtype=float)
    coef[mask] = target_constraint[mask] / (estimated_constraint[mask] + 1e-10)
    penalty[mask] = np.power(coef[mask], beta)
    return penalty * value


def compute_action_jump_metrics(
    avg_alphas: np.ndarray,
    adv_indices: np.ndarray | list[int] | slice,
    *,
    rel_jump_threshold: float = 0.5,
    eps: float = 1e-6,
) -> dict[str, list[float]]:
    """Per-advertiser action-jump smoothness metrics from a per-tick alpha series.

    Measures how frequently and how sharply alpha changes across ticks,
    useful for evaluating pacing-control stability.

    Args:
        avg_alphas: ``(T, N)`` mean alpha per tick per advertiser.
        adv_indices: Indices selecting the advertisers for an agent.
        rel_jump_threshold: Relative jump threshold for ``jump_rate``.
        eps: Small epsilon for numerical stability.

    Returns:
        Dict with per-advertiser lists:
        ``mean_abs_delta_alpha_list``, ``p95_abs_delta_alpha_list``,
        ``jump_rate_rel_list``, ``oscillation_rate_list``.
    """
    alphas = np.asarray(avg_alphas, dtype=np.float64)
    alphas = np.nan_to_num(alphas, nan=0.0, posinf=0.0, neginf=0.0)
    alphas = alphas[:, adv_indices]

    T, A = alphas.shape
    if T < 2:
        zeros = [0.0] * int(A)
        return {
            "mean_abs_delta_alpha_list": zeros,
            "p95_abs_delta_alpha_list": zeros,
            "jump_rate_rel_list": zeros,
            "oscillation_rate_list": zeros,
        }

    prev = alphas[:-1]
    nxt = alphas[1:]
    active = (prev != 0.0) & (nxt != 0.0)

    delta = nxt - prev
    abs_delta = np.abs(delta)
    abs_delta = np.where(active, abs_delta, np.nan)

    mean_abs_delta = np.nanmean(abs_delta, axis=0)
    p95_abs_delta = np.nanquantile(abs_delta, 0.95, axis=0)

    denom = np.maximum(np.abs(prev), eps)
    rel = abs_delta / denom
    jump_rate_rel = np.nanmean(rel > float(rel_jump_threshold), axis=0)

    s = np.sign(delta)
    s = np.where(active, s, 0.0)
    s0 = s[:-1]
    s1 = s[1:]
    valid = (s0 != 0.0) & (s1 != 0.0)
    flips = valid & ((s0 * s1) < 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        osc = np.where(valid.sum(axis=0) > 0, flips.sum(axis=0) / valid.sum(axis=0), 0.0)

    mean_abs_delta = np.nan_to_num(mean_abs_delta, nan=0.0, posinf=0.0, neginf=0.0)
    p95_abs_delta = np.nan_to_num(p95_abs_delta, nan=0.0, posinf=0.0, neginf=0.0)
    jump_rate_rel = np.nan_to_num(jump_rate_rel, nan=0.0, posinf=0.0, neginf=0.0)
    osc = np.nan_to_num(osc, nan=0.0, posinf=0.0, neginf=0.0)

    return {
        "mean_abs_delta_alpha_list": mean_abs_delta.astype(float).tolist(),
        "p95_abs_delta_alpha_list": p95_abs_delta.astype(float).tolist(),
        "jump_rate_rel_list": jump_rate_rel.astype(float).tolist(),
        "oscillation_rate_list": osc.astype(float).tolist(),
    }


def calculate_agent_mean_score_above_quantile(df: pl.DataFrame, quantile: float = 0.5) -> pl.DataFrame:
    df_score = (
        df
        .explode("score_list")
        .select(
            agent=pl.col("agent_name"),
            score=pl.col("score_list"),
        )
        .group_by("agent")
        .agg(
            score=(
                pl.col("score")
                .filter(pl.col("score") > pl.col("score").quantile(quantile))
                .mean()
            ),
        )
    )
    return df_score
