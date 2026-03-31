"""Training script for CBD Aligner's Trajectory Return Model.

Trains a return model to predict trajectory-level returns from state sequences.
The trained model is used by the CBD Aligner for gradient-based trajectory
refinement at inference (Paper Eq. 14).

Usage:
    python train_return_model.py
    python train_return_model.py --model_cfg.model_type=unet
    python train_return_model.py --model_cfg.embedding_dim=256 --model_cfg.num_layers=6
"""

from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
import logging

import draccus
import lightning as L
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

try:
    from lightning.pytorch.callbacks import RichModelSummary
except ImportError:
    from lightning.pytorch.callbacks import ModelSummary as RichModelSummary

import torch

torch.set_float32_matmul_precision("high")

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

from rlbidder.constants import NUM_TICKS, DEFAULT_SEED
from rlbidder.agents.return_model import ReturnModelModule, ReturnModelDataModule
from rlbidder.trackio_logger import TrackioLogger
from rlbidder.utils import configure_logging, get_progress_bar_callback

DEFAULT_STATE_SPEC = "auctionnet_16"


@dataclass
class DataConfig:
    dd_traj_path: str = str(PROJECT_ROOT / "data" / "processed" / "trajectories.npz")
    batch_size: int = 512
    seq_len: int = NUM_TICKS
    state_spec_name: str = DEFAULT_STATE_SPEC
    val_fraction: float = 0.1
    num_workers: int = 4
    seed: int = DEFAULT_SEED


@dataclass
class ModelConfig:
    model_type: str = "transformer"  # "transformer" or "unet"
    lr: float = 2e-4
    weight_decay: float = 1e-4
    # Transformer params
    embedding_dim: int = 128
    intermediate_size: int = 256
    num_layers: int = 4
    num_heads: int = 4
    dropout: float = 0.1
    # UNet params
    model_dim: int = 128
    dim_mults: tuple[int, ...] = (1, 2, 2, 2)


@dataclass
class TrainConfig:
    seed: int = DEFAULT_SEED
    max_epochs: int = 500
    model_dir: str = str(CURRENT_DIR / "checkpoints" / "return_model")
    accelerator: str = "gpu"
    devices: int | str | list[int] = 1
    log_every_n_steps: int = 50
    val_check_interval: float = 1.0  # validate every epoch
    patience: int = 50
    enable_trackio_logger: bool = True
    run_name: str = field(default_factory=lambda: f"return_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    precision: str = "bf16-mixed"  # "32-true" | "bf16-mixed" | "16-mixed" — training dtype


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model_cfg: ModelConfig = field(default_factory=ModelConfig)
    train_cfg: TrainConfig = field(default_factory=TrainConfig)


@draccus.wrap()
def main(cfg: Config = Config()) -> None:
    L.seed_everything(cfg.train_cfg.seed, workers=True)

    datamodule = ReturnModelDataModule(
        dd_traj_path=cfg.data.dd_traj_path,
        seq_len=cfg.data.seq_len,
        batch_size=cfg.data.batch_size,
        val_fraction=cfg.data.val_fraction,
        seed=cfg.data.seed,
        num_workers=cfg.data.num_workers,
        state_spec_name=cfg.data.state_spec_name,
    )

    # Need state_dim from dataset — setup to get it
    datamodule.setup("fit")
    state_dim = datamodule.state_dim

    model = ReturnModelModule(
        model_type=cfg.model_cfg.model_type,
        state_dim=state_dim,
        seq_len=cfg.data.seq_len,
        lr=cfg.model_cfg.lr,
        weight_decay=cfg.model_cfg.weight_decay,
        embedding_dim=cfg.model_cfg.embedding_dim,
        intermediate_size=cfg.model_cfg.intermediate_size,
        num_layers=cfg.model_cfg.num_layers,
        num_heads=cfg.model_cfg.num_heads,
        dropout=cfg.model_cfg.dropout,
        model_dim=cfg.model_cfg.model_dim,
        dim_mults=cfg.model_cfg.dim_mults,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.train_cfg.model_dir,
        filename="best",
        monitor="val/spearman",
        mode="max",
        save_top_k=1,
        auto_insert_metric_name=False,
        enable_version_counter=False,
        save_last=True,
        verbose=True,
    )

    early_stopping_callback = EarlyStopping(
        monitor="val/spearman",
        mode="max",
        patience=cfg.train_cfg.patience,
        strict=False,
    )

    logger = False
    if cfg.train_cfg.enable_trackio_logger:
        logger = TrackioLogger(project="rlbidder", experiment=cfg.train_cfg.run_name)

    trainer = L.Trainer(
        logger=logger,
        precision=cfg.train_cfg.precision,
        accelerator=cfg.train_cfg.accelerator,
        devices=cfg.train_cfg.devices,
        max_epochs=cfg.train_cfg.max_epochs,
        val_check_interval=cfg.train_cfg.val_check_interval,
        num_sanity_val_steps=0,
        callbacks=[
            checkpoint_callback,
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
