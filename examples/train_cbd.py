"""Training script for CBD-Completer model.

This script trains the CBD-Completer diffusion model for auto-bidding.

Usage:
    python train_cbd.py
    python train_cbd.py --model_cfg.embedding_dim=128 --train_cfg.max_steps=100000
"""

from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
import logging

import draccus
import lightning as L
from rlbidder.trackio_logger import TrackioLogger
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

try:
    from lightning.pytorch.callbacks import RichModelSummary
except ImportError:
    from lightning.pytorch.callbacks import ModelSummary as RichModelSummary

import torch

torch.set_float32_matmul_precision("high")

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

from rlbidder.constants import NUM_TICKS, DEFAULT_SEED, DEFAULT_VAL_PERIODS

DEFAULT_STATE_SPEC = "auctionnet_16"
from rlbidder.agents.cbd import CBDModel
from rlbidder.data.data_module import OfflineDDDataModule
from rlbidder.utils import CustomValidationCallback, MultiObjectiveMonitorCallback, get_progress_bar_callback, configure_logging


@dataclass
class DataConfig:
    """Data configuration for CBD training."""
    dd_traj_path: str = str(PROJECT_ROOT / "data" / "processed" / "trajectories.npz")
    data_dir: str = str(PROJECT_ROOT / "data" / "processed")
    scaler_dir: str = str(PROJECT_ROOT / "data" / "scaled_transitions")
    batch_size: int = 512
    seq_len: int = NUM_TICKS
    seed: int = DEFAULT_SEED
    evaluator_type: str = "offline"  # "offline" | "online" for validation
    reward_type: str = "dense"  # "dense" | "sparse"
    normalize_states: bool = True


@dataclass
class ModelConfig:
    """Model configuration for CBD-Completer."""
    state_spec_name: str = DEFAULT_STATE_SPEC
    action_dim: int = 1
    seq_len: int = NUM_TICKS
    embedding_dim: int = 256
    condition_dropout: float = 0.25  # Returns conditioning dropout (training only)
    lr: float = 7.154e-5
    weight_decay: float = 1e-4       # AdamW weight decay for UNet and IDM (not applied to alpha)
    num_inference_steps: int = 40
    fm_beta_alpha: float = 1.5      # Beta(alpha, 1) for FM timestep sampling
    target_return: float = 1.09
    target_entropy: float = -0.7    # IDM entropy target (matches natural equilibrium)
    alpha_init_value: float = 0.1    # Initial IDM entropy temperature (low to avoid std explosion)
    idm_bc_alpha: float = 2.0       # NLL weight vs entropy (must dominate alpha_init)
    w_idm: float = 0.5             # IDM loss weight (diffusion loss fixed at 1.0)
    idm_hidden_dim: int = 512      # Hidden dimension for inverse dynamics MLP
    idm_std_softplus_bias: float = 1.38   # Match other agents; alpha auto-tunes entropy
    aligner_lambda: float = 0.0001  # Gradient step size for the Aligner at inference (Eq. 14)
    val_use_aligner: bool = False   # Whether to use the Aligner during validation
    grad_clip_norm: float | None = 1.0  # Max gradient norm for UNet and IDM params (None to disable)
    val_metric: str = "mean_score"


@dataclass
class CheckpointConfig:
    """Checkpoint configuration."""
    monitor: str | None = None
    mode: str = "max"
    save_top_k: int = 1
    filename: str = "best"
    enable_version_counter: bool = False
    every_n_train_steps: int | None = None
    every_n_epochs: int = 10


@dataclass
class EarlyStoppingConfig:
    monitor: str | None = None  # if None, use val_metric from ModelConfig
    mode: str = "max"
    patience: int = 50
    strict: bool = False


@dataclass
class TrainConfig:
    """Training configuration."""
    seed: int = DEFAULT_SEED
    max_steps: int = 300_000
    val_check_interval: int = 10_000
    initial_validation_steps: list[int] = field(default_factory=lambda: [100, 1_000, 5_000])
    model_dir: str = str(CURRENT_DIR / "checkpoints" / "cbd")
    return_model_dir: str | None = None
    return_model_checkpoint_file: str = "best.ckpt"
    accelerator: str = "gpu"
    devices: int | str | list[int] = 1
    log_every_n_steps: int = 1_000
    enable_trackio_logger: bool = True
    run_name: str = field(default_factory=lambda: f"cbd_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    precision: str = "bf16-mixed"  # "32-true" | "bf16-mixed" | "16-mixed" — training dtype


@dataclass
class Config:
    """Full configuration for CBD training."""
    data: DataConfig = field(default_factory=DataConfig)
    model_cfg: ModelConfig = field(default_factory=ModelConfig)
    train_cfg: TrainConfig = field(default_factory=TrainConfig)
    checkpoint_cfg: CheckpointConfig = field(default_factory=CheckpointConfig)
    early_stopping_cfg: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)


@draccus.wrap()
def main(cfg: Config = Config()) -> None:
    L.seed_everything(cfg.train_cfg.seed, workers=True)

    datamodule = OfflineDDDataModule(
        dd_traj_path=cfg.data.dd_traj_path,
        data_dir=Path(cfg.data.data_dir),
        scaler_dir=Path(cfg.data.scaler_dir),
        seq_len=cfg.data.seq_len,
        seed=cfg.data.seed,
        batch_size=cfg.data.batch_size,
        reward_type=cfg.data.reward_type,
        val_periods=DEFAULT_VAL_PERIODS,
        evaluator_type=cfg.data.evaluator_type,
        normalize_states=cfg.data.normalize_states,
        state_spec_name=cfg.model_cfg.state_spec_name,
    )

    model = CBDModel(
        state_spec_name=cfg.model_cfg.state_spec_name,
        action_dim=cfg.model_cfg.action_dim,
        seq_len=cfg.model_cfg.seq_len,
        embedding_dim=cfg.model_cfg.embedding_dim,
        condition_dropout=cfg.model_cfg.condition_dropout,
        lr=cfg.model_cfg.lr,
        weight_decay=cfg.model_cfg.weight_decay,
        num_inference_steps=cfg.model_cfg.num_inference_steps,
        fm_beta_alpha=cfg.model_cfg.fm_beta_alpha,
        target_return=cfg.model_cfg.target_return,
        target_entropy=cfg.model_cfg.target_entropy,
        alpha_init_value=cfg.model_cfg.alpha_init_value,
        idm_bc_alpha=cfg.model_cfg.idm_bc_alpha,
        w_idm=cfg.model_cfg.w_idm,
        idm_hidden_dim=cfg.model_cfg.idm_hidden_dim,
        idm_std_softplus_bias=cfg.model_cfg.idm_std_softplus_bias,
        aligner_lambda=cfg.model_cfg.aligner_lambda,
        return_model_dir=cfg.train_cfg.return_model_dir,
        return_model_checkpoint_file=cfg.train_cfg.return_model_checkpoint_file,
        val_use_aligner=cfg.model_cfg.val_use_aligner,
        grad_clip_norm=cfg.model_cfg.grad_clip_norm,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.train_cfg.model_dir,
        filename=cfg.checkpoint_cfg.filename,
        monitor=f"val/{cfg.model_cfg.val_metric}" if cfg.checkpoint_cfg.monitor is None else cfg.checkpoint_cfg.monitor,
        mode=cfg.checkpoint_cfg.mode,
        auto_insert_metric_name=False,
        save_top_k=cfg.checkpoint_cfg.save_top_k,
        enable_version_counter=cfg.checkpoint_cfg.enable_version_counter,
        every_n_train_steps=cfg.checkpoint_cfg.every_n_train_steps,
        save_last=True,
        verbose=True,
    )
    checkpoint_epoch_cb = ModelCheckpoint(
        dirpath=cfg.train_cfg.model_dir,
        filename="{epoch}",
        every_n_epochs=cfg.checkpoint_cfg.every_n_epochs,
        save_on_train_epoch_end=True,
    )

    early_stopping_callback = EarlyStopping(
        monitor=f"val/{cfg.model_cfg.val_metric}" if cfg.early_stopping_cfg.monitor is None else cfg.early_stopping_cfg.monitor,
        mode=cfg.early_stopping_cfg.mode,
        patience=cfg.early_stopping_cfg.patience,
        strict=cfg.early_stopping_cfg.strict,
    )

    logger = False
    if cfg.train_cfg.enable_trackio_logger:
        logger = TrackioLogger(project="rlbidder", experiment=cfg.train_cfg.run_name)

    custom_validation_callback = CustomValidationCallback(
        initial_validation_steps=cfg.train_cfg.initial_validation_steps,
        val_check_interval=cfg.train_cfg.val_check_interval,
    )
    mo_callback = MultiObjectiveMonitorCallback(
        obj0_key="val/mean_returns",
        obj1_key="val/mean_score",
    )

    trainer = L.Trainer(
        logger=logger,
        precision=cfg.train_cfg.precision,
        accelerator=cfg.train_cfg.accelerator,
        devices=cfg.train_cfg.devices,
        max_steps=cfg.train_cfg.max_steps,
        val_check_interval=cfg.train_cfg.val_check_interval,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        callbacks=[
            custom_validation_callback,
            mo_callback,
            checkpoint_callback,
            checkpoint_epoch_cb,
            early_stopping_callback,
            get_progress_bar_callback(refresh_rate=100),
            RichModelSummary(max_depth=2),
        ],
        log_every_n_steps=cfg.train_cfg.log_every_n_steps,
    )
    trainer.fit(model, datamodule=datamodule)


if __name__ == "__main__":
    configure_logging(level=logging.INFO)
    main()
