"""Lightweight PyTorch Lightning logger backed by Trackio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import trackio
from lightning.pytorch.loggers.logger import Logger
from lightning.pytorch.utilities import rank_zero_only


class TrackioLogger(Logger):
    """PyTorch Lightning logger that delegates to :pypi:`trackio`.

    Trackio mirrors the wandb API (``trackio.init / .log / .finish``)
    and stores metrics in a local SQLite database with an optional
    Gradio dashboard (``trackio show``).

    Args:
        project: Trackio project name.
        experiment: Experiment / run name (used as ``Logger.name``).
        trackio_dir: Directory for Trackio's SQLite database.
            Sets ``TRACKIO_DIR`` env-var before the first ``trackio.init``.
            When *None*, Trackio falls back to its default
            (``~/.cache/huggingface/trackio``).
        **trackio_kwargs: Forwarded to ``trackio.init``.
    """

    def __init__(
        self,
        project: str,
        experiment: str,
        *,
        trackio_dir: str | Path | None = None,
        resume: str = "allow",
        **trackio_kwargs: Any,
    ) -> None:
        super().__init__()
        self._project = project
        self._experiment = experiment
        self._trackio_dir = trackio_dir
        self._resume = resume
        self._trackio_kwargs = trackio_kwargs
        self._initialized = False

    def _ensure_init(self) -> None:
        if not self._initialized:
            if self._trackio_dir is not None:
                path = Path(self._trackio_dir).resolve()
                path.mkdir(parents=True, exist_ok=True)
                os.environ["TRACKIO_DIR"] = str(path)
                # TRACKIO_DIR is resolved at import time, so the env-var alone
                # is too late. Patch the module-level constant in every module
                # that caches it via `from trackio.utils import TRACKIO_DIR`.
                import trackio.utils as _tu
                import trackio.sqlite_storage as _ss

                _tu.TRACKIO_DIR = path
                _tu.MEDIA_DIR = path / "media"
                _ss.TRACKIO_DIR = path
                trackio.TRACKIO_DIR = path
            trackio.init(
                project=self._project,
                name=self._experiment,
                resume=self._resume,
                **self._trackio_kwargs,
            )
            self._initialized = True

    @property
    def name(self) -> str:
        return self._experiment

    @property
    def version(self) -> str | int:
        return 0

    @rank_zero_only
    def log_hyperparams(self, params: dict[str, Any] | Any) -> None:
        self._ensure_init()
        if hasattr(params, "__dict__"):
            params = vars(params)
        if isinstance(params, dict):
            trackio.config.update(params)

    @rank_zero_only
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self._ensure_init()
        trackio.log(metrics, step=step)

    @rank_zero_only
    def finalize(self, status: str) -> None:
        if self._initialized:
            trackio.finish()
            self._initialized = False
