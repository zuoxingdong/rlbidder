"""General utilities shared across rlbidder."""

import hashlib
import logging
import sys
from typing import Any, Iterable, Optional

try:
    from rich.logging import RichHandler
except Exception:  # pragma: no cover - optional dependency
    RichHandler = None

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import TQDMProgressBar
from sklearn.metrics import max_error, mean_absolute_percentage_error, r2_score

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def is_interactive_stdout() -> bool:
    """Return ``True`` if stdout appears to be an interactive TTY."""

    try:
        return sys.stdout.isatty()
    except Exception:  # pragma: no cover - defensive
        return False


def get_progress_bar_callback(*, refresh_rate: int = 100, **kwargs: Any) -> TQDMProgressBar:
    """Return a Lightning progress bar suited for the current environment."""

    if is_interactive_stdout():
        try:  # pragma: no cover - optional dependency
            from lightning.pytorch.callbacks import RichProgressBar
        except ImportError:  # pragma: no cover - Rich not installed
            pass
        else:
            return RichProgressBar(refresh_rate=refresh_rate, **kwargs)

    return TQDMProgressBar(refresh_rate=refresh_rate, **kwargs)


def configure_logging(
    level: int = logging.INFO,
    *,
    force: bool = True,
    extra_handlers: Optional[Iterable[logging.Handler]] = None,
    rich_tracebacks: bool = True,
    show_time: bool = True,
    show_path: bool = True,
) -> None:
    """Configure global logging with Rich when available.

    Args:
        level: Logging level passed to :func:`logging.basicConfig`.
        force: Force reconfiguration even if the root logger already has handlers.
        extra_handlers: Optional additional handlers to append.
        rich_tracebacks: Enable Rich tracebacks when Rich is present.
        show_time: Show timestamps in Rich handler output.
        show_path: Show path information in Rich handler output.
    """

    handlers: list[logging.Handler] = []
    if RichHandler is not None:
        handlers.append(
            RichHandler(
                rich_tracebacks=rich_tracebacks,
                show_time=show_time,
                show_path=show_path,
            )
        )

    if extra_handlers:
        handlers.extend(extra_handlers)

    logging.basicConfig(
        level=level,
        format="%(message)s" if handlers else "%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers or None,
        force=force,
    )


def generate_seeds(
    base_seed: int, 
    num_seeds: int, 
    max_value: int = 2**32 - 1,
) -> list[int]:
    """Derive deterministic child seeds from a base seed.

    The function hashes ``"{base_seed}-{i}"`` using SHA-256 for each index ``i``
    and folds the digest into the ``[0, max_value]`` range. This allows us to
    deterministically expand a single seed into a reproducible sequence while
    still being compatible with ``numpy.random.default_rng`` and Lightning's
    ``L.seed_everything``.

    Args:
        base_seed: Starting seed (normally the value passed to
            ``L.seed_everything``).
        num_seeds: Number of derived seeds to generate.
        max_value: Upper bound for generated seeds (defaults to ``2**32 - 1`` to
            match NumPy's uint32 range).

    Returns:
        List of ``num_seeds`` integers suitable for NumPy/PyTorch RNGs.
    """

    seeds: list[int] = []
    for i in range(num_seeds):
        key = f"{base_seed}-{i}".encode("utf-8")
        digest = hashlib.sha256(key).digest()
        # Use first 8 bytes for a 64-bit integer seed, then mod to fit numpy's uint32 range
        seed = int.from_bytes(digest[:8], "big") % (max_value + 1)
        seeds.append(seed)
    return seeds


def regression_report(
    y_true: torch.Tensor | np.ndarray,
    y_pred: torch.Tensor | np.ndarray,
    prefix: str = "",
) -> dict[str, float]:
    if torch.is_tensor(y_true):
        y_true = y_true.detach().cpu().numpy()
    if torch.is_tensor(y_pred):
        y_pred = y_pred.detach().cpu().numpy()

    return {
        f"{prefix}r2": r2_score(y_true=y_true, y_pred=y_pred),
        f"{prefix}mape": mean_absolute_percentage_error(y_true=y_true, y_pred=y_pred),
        f"{prefix}max_err": max_error(y_true=y_true, y_pred=y_pred),
    }


def _metric_to_float(x: object) -> float | None:
    """Safely convert a metric value (tensor or scalar) to float."""
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        if x.numel() != 1:
            return None
        x = x.detach()
        if x.is_cuda:
            x = x.cpu()
        x = x.item()
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    import math

    return v if math.isfinite(v) else None


class CustomValidationCallback(L.Callback):
    """Custom callback to run validation at specific initial steps."""
    
    def __init__(self, initial_validation_steps: list[int], val_check_interval: int) -> None:
        super().__init__()
        self.initial_validation_steps = sorted(initial_validation_steps)
        self.val_check_interval = val_check_interval
        self.completed_initial_steps = set()
        self.last_interval_change = -1
        
    def on_train_batch_start(self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int) -> None:
        current_step = trainer.global_step
        # Only change val_check_interval if we haven't changed it recently
        if current_step != self.last_interval_change:
            # Check if we're about to hit an initial validation step
            if current_step + 1 in self.initial_validation_steps:
                trainer.val_check_batch = 1
            else:
                trainer.val_check_batch = self.val_check_interval
            self.last_interval_change = current_step


class MultiObjectiveMonitorCallback(L.Callback):
    """Multi-objective monitor callback for hyperparameter tuning.

    Computes a scalar "mo_monitor" metric from two objectives that can be used
    by ModelCheckpoint and EarlyStopping. Tracks the best (obj0, obj1) pair seen
    during training based on this monitor.

    Methods:
        - "hypervolume": d0 * d1 where d_i = max(0, obj_i - ref_i)
        - "weighted_sum": w0 * obj0 + w1 * obj1
        - "maximin": min(w0 * obj0, w1 * obj1)
    """

    def __init__(
        self,
        obj0_key: str = "val/mean_returns",
        obj1_key: str = "val/mean_score",
        monitor_key: str = "val/mo_monitor",
        method: str = "hypervolume",
        ref0: float = 0.0,
        ref1: float = 0.0,
        w0: float = 1.0,
        w1: float = 1.0,
    ) -> None:
        super().__init__()
        self.obj0_key = obj0_key
        self.obj1_key = obj1_key
        self.monitor_key = monitor_key
        self.method = method
        self.ref0 = ref0
        self.ref1 = ref1
        self.w0 = w0
        self.w1 = w1
        self.has_best: bool = False
        self.best_monitor: float = float("-inf")
        self.best_obj0: float = float("nan")
        self.best_obj1: float = float("nan")
        self.best_step: int = -1

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.has_best = False
        self.best_monitor = float("-inf")
        self.best_obj0 = float("nan")
        self.best_obj1 = float("nan")
        self.best_step = -1

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        metrics = trainer.callback_metrics
        obj0 = _metric_to_float(metrics.get(self.obj0_key))
        obj1 = _metric_to_float(metrics.get(self.obj1_key))
        if obj0 is None or obj1 is None:
            trainer.callback_metrics[self.monitor_key] = torch.tensor(-1e18, device=pl_module.device)
            return
        if self.method == "hypervolume":
            d0 = max(0.0, obj0 - self.ref0)
            d1 = max(0.0, obj1 - self.ref1)
            monitor = d0 * d1
        elif self.method == "maximin":
            monitor = min(self.w0 * obj0, self.w1 * obj1)
        else:
            monitor = self.w0 * obj0 + self.w1 * obj1
        monitor_t = torch.tensor(float(monitor), dtype=torch.float32, device=pl_module.device)
        trainer.callback_metrics[self.monitor_key] = monitor_t
        step = int(getattr(trainer, "global_step", -1))
        if (not self.has_best) or (monitor > self.best_monitor):
            self.has_best = True
            self.best_monitor = float(monitor)
            self.best_obj0 = float(obj0)
            self.best_obj1 = float(obj1)
            self.best_step = step

    def best_values(self) -> tuple[float, float] | None:
        """Return the best (obj0, obj1) pair seen, or None if no valid pair recorded."""
        return (self.best_obj0, self.best_obj1) if self.has_best else None
