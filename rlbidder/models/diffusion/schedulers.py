"""Diffusion Schedulers for CBD-Completer.

This module provides factory functions for creating HuggingFace Diffusers schedulers
configured for the CBD-Completer method. The schedulers handle noise scheduling
for both training (DDPM) and fast inference (DDIM).

Key design decisions:
    - prediction_type="sample": CBD predicts clean x0 directly (not noise epsilon)
    - cosine beta schedule: Matches the original CBD paper implementation
    - Small number of steps: 10 train, 5 inference (auto-bidding has short horizons)
"""

from diffusers import DDPMScheduler, DDIMScheduler


def create_ddpm_scheduler(
    num_train_timesteps: int = 10,
    beta_schedule: str = "squaredcos_cap_v2",
    prediction_type: str = "sample",
    clip_sample: bool = True,
    clip_sample_range: float = 1.0,
) -> DDPMScheduler:
    """Create a DDPM scheduler for training.

    The DDPM scheduler is used during training to:
    1. Add noise to clean trajectories via `add_noise()`
    2. Compute training targets

    Args:
        num_train_timesteps: Number of diffusion steps. Default 10 for fast training.
        beta_schedule: Noise schedule. "squaredcos_cap_v2" is HF's cosine schedule.
        prediction_type: What the model predicts. "sample" means predicting x0 directly.
        clip_sample: Whether to clip samples to [-clip_sample_range, clip_sample_range].
        clip_sample_range: Clipping range for samples.

    Returns:
        Configured DDPMScheduler instance.
    """
    return DDPMScheduler(
        num_train_timesteps=num_train_timesteps,
        beta_schedule=beta_schedule,
        prediction_type=prediction_type,
        clip_sample=clip_sample,
        clip_sample_range=clip_sample_range,
        # Variance type for sampling - use fixed_small for stability
        variance_type="fixed_small",
    )


def create_ddim_scheduler(
    num_train_timesteps: int = 10,
    num_inference_steps: int = 5,
    beta_schedule: str = "squaredcos_cap_v2",
    prediction_type: str = "sample",
    clip_sample: bool = True,
    clip_sample_range: float = 1.0,
    eta: float = 0.0,
) -> DDIMScheduler:
    """Create a DDIM scheduler for fast inference.

    DDIM (Denoising Diffusion Implicit Models) enables faster sampling by
    skipping timesteps while maintaining sample quality. For auto-bidding
    with short horizons, we use 5 inference steps.

    Args:
        num_train_timesteps: Number of training timesteps (must match training scheduler).
        num_inference_steps: Number of inference steps. Default 5 for fast inference.
        beta_schedule: Noise schedule. Must match training scheduler.
        prediction_type: What the model predicts. Must match training scheduler.
        clip_sample: Whether to clip samples.
        clip_sample_range: Clipping range for samples.
        eta: DDIM eta parameter. 0 = deterministic, 1 = DDPM-like stochasticity.

    Returns:
        Configured DDIMScheduler instance with inference steps set.
    """
    scheduler = DDIMScheduler(
        num_train_timesteps=num_train_timesteps,
        beta_schedule=beta_schedule,
        prediction_type=prediction_type,
        clip_sample=clip_sample,
        clip_sample_range=clip_sample_range,
        # Set timestep spacing for inference
        timestep_spacing="leading",
        # Rescale betas for numerical stability
        rescale_betas_zero_snr=False,
    )
    # Pre-set the inference timesteps
    scheduler.set_timesteps(num_inference_steps)
    scheduler.eta = eta
    return scheduler
