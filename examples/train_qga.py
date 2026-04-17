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
except ImportError:  # pragma: no cover
    from lightning.pytorch.callbacks import ModelSummary as RichModelSummary

import torch

torch.set_float32_matmul_precision("high")

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

from rlbidder.constants import NUM_TICKS, DEFAULT_SEED, DEFAULT_VAL_PERIODS
DEFAULT_STATE_SPEC = "auctionnet_16"
from rlbidder.agents.qga import QGAModel  # noqa: E402
from rlbidder.data.data_module import OfflineDTDataModule  # noqa: E402
from rlbidder.utils import CustomValidationCallback, MultiObjectiveMonitorCallback, get_progress_bar_callback, configure_logging  # noqa: E402


@dataclass
class DataConfig:
    dt_traj_path: str = str(PROJECT_ROOT / "data" / "processed" / "trajectories.npz")
    data_dir: str = str(PROJECT_ROOT / "data" / "processed")
    scaler_dir: str = str(PROJECT_ROOT / "data" / "scaled_transitions")
    batch_size: int = 128
    seq_len: int = 20
    seed: int = DEFAULT_SEED
    evaluator_type: str = "offline"  # "offline" | "online" for validation
    reward_type: str = "dense"  # "dense" | "sparse" — must match DT dataset build


@dataclass
class ModelConfig:
    # ---- DT hyperparams ----
    state_spec_name: str = DEFAULT_STATE_SPEC
    action_dim: int = 1
    seq_len: int = 20
    episode_len: int = NUM_TICKS
    embedding_dim: int = 128
    intermediate_size: int = 512
    num_layers: int = 7
    num_heads: int = 8
    lr: float = 4.895e-3
    weight_decay: float = 0.01
    use_lr_scheduler: bool = False
    lr_warmup_steps: int = 30_000
    lr_constant_steps: int = 180_000
    lr_min: float = 1e-8
    rtg_scale: float = 45.0  # score-to-go P95 (dense rewards)
    target_rtg: float = 1.3
    target_entropy: float | None = 0.2217
    alpha_init_value: float = 0.03662
    actor_grad_clip_norm: float = 0.1723
    mean_l2_coeff: float = 6.289e-4
    std_l2_coeff: float = 8.775e-4
    std_softplus_bias: float = 1.887
    bc_alpha: float = 0.2474
    val_metric: str = "mean_score"
    # ---- Q-regularization hyperparams ----
    q_reg_coeff: float = 1.604
    gamma: float = 0.9795
    tau: float = 0.005
    num_q_models: int = 5
    q_hidden_sizes: list[int] = field(default_factory=lambda: [256] * 4)
    hlg_q_num_atoms: int = 201
    hlg_q_vmin: float = -7.0
    hlg_q_vmax: float = 65.0
    hlg_q_sigma_to_bin_width_ratio: float = 0.9
    hlg_q_prior_scale: float = 27.14
    enable_q_normalization: bool = False
    expectile_tau: float = 0.8032
    lr_critic: float = 4.108e-4
    lr_value: float = 9.572e-4
    critic_grad_clip_norm: float = 1.0
    value_grad_clip_norm: float = 1.0
    reweight_w: float = 0.01835
    reward_scale: float = 14.0
    reward_bias: float = 0.9


@dataclass
class CheckpointConfig:
    monitor: str | None = None
    mode: str = "max"
    save_top_k: int = 1
    filename: str = "best"
    enable_version_counter: bool = False
    every_n_train_steps: int | None = None
    every_n_epochs: int = 10


@dataclass
class EarlyStoppingConfig:
    monitor: str | None = None
    mode: str = "max"
    patience: int = 15
    strict: bool = False


@dataclass
class TrainConfig:
    seed: int = DEFAULT_SEED
    max_steps: int = 300_000
    val_check_interval: int = 10_000
    initial_validation_steps: list[int] = field(default_factory=lambda: [100, 1_000, 5_000])
    model_dir: str = str(CURRENT_DIR / "checkpoints" / "qga")
    accelerator: str = "gpu"
    devices: int | str | list[int] = 1
    log_every_n_steps: int = 1_000
    enable_trackio_logger: bool = True
    run_name: str = field(default_factory=lambda: f"qga_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    precision: str = "bf16-mixed"  # "32-true" | "bf16-mixed" | "16-mixed" — training dtype


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model_cfg: ModelConfig = field(default_factory=ModelConfig)
    train_cfg: TrainConfig = field(default_factory=TrainConfig)
    checkpoint_cfg: CheckpointConfig = field(default_factory=CheckpointConfig)
    early_stopping_cfg: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)


@draccus.wrap()
def main(cfg: Config = Config()) -> None:
    """Main training routine for QGA (Q-Regularized DT)."""
    L.seed_everything(cfg.train_cfg.seed, workers=True)

    datamodule = OfflineDTDataModule(
        dt_traj_path=cfg.data.dt_traj_path,
        data_dir=Path(cfg.data.data_dir),
        scaler_dir=Path(cfg.data.scaler_dir),
        seq_len=cfg.data.seq_len,
        seed=cfg.data.seed,
        batch_size=cfg.data.batch_size,
        reward_type=cfg.data.reward_type,
        val_periods=DEFAULT_VAL_PERIODS,
        evaluator_type=cfg.data.evaluator_type,
    )

    model = QGAModel(
        action_dim=cfg.model_cfg.action_dim,
        seq_len=cfg.model_cfg.seq_len,
        episode_len=cfg.model_cfg.episode_len,
        embedding_dim=cfg.model_cfg.embedding_dim,
        intermediate_size=cfg.model_cfg.intermediate_size,
        num_layers=cfg.model_cfg.num_layers,
        num_heads=cfg.model_cfg.num_heads,
        lr=cfg.model_cfg.lr,
        weight_decay=cfg.model_cfg.weight_decay,
        use_lr_scheduler=cfg.model_cfg.use_lr_scheduler,
        lr_warmup_steps=cfg.model_cfg.lr_warmup_steps,
        lr_constant_steps=cfg.model_cfg.lr_constant_steps,
        lr_min=cfg.model_cfg.lr_min,
        rtg_scale=cfg.model_cfg.rtg_scale,
        target_rtg=cfg.model_cfg.target_rtg,
        target_entropy=cfg.model_cfg.target_entropy,
        alpha_init_value=cfg.model_cfg.alpha_init_value,
        actor_grad_clip_norm=cfg.model_cfg.actor_grad_clip_norm,
        mean_l2_coeff=cfg.model_cfg.mean_l2_coeff,
        std_l2_coeff=cfg.model_cfg.std_l2_coeff,
        std_softplus_bias=cfg.model_cfg.std_softplus_bias,
        bc_alpha=cfg.model_cfg.bc_alpha,
        val_metric=cfg.model_cfg.val_metric,
        state_spec_name=cfg.model_cfg.state_spec_name,
        reward_type=cfg.data.reward_type,
        q_reg_coeff=cfg.model_cfg.q_reg_coeff,
        gamma=cfg.model_cfg.gamma,
        tau=cfg.model_cfg.tau,
        num_q_models=cfg.model_cfg.num_q_models,
        q_hidden_sizes=cfg.model_cfg.q_hidden_sizes,
        hlg_q_num_atoms=cfg.model_cfg.hlg_q_num_atoms,
        hlg_q_vmin=cfg.model_cfg.hlg_q_vmin,
        hlg_q_vmax=cfg.model_cfg.hlg_q_vmax,
        hlg_q_sigma_to_bin_width_ratio=cfg.model_cfg.hlg_q_sigma_to_bin_width_ratio,
        hlg_q_prior_scale=cfg.model_cfg.hlg_q_prior_scale,
        enable_q_normalization=cfg.model_cfg.enable_q_normalization,
        expectile_tau=cfg.model_cfg.expectile_tau,
        lr_critic=cfg.model_cfg.lr_critic,
        lr_value=cfg.model_cfg.lr_value,
        critic_grad_clip_norm=cfg.model_cfg.critic_grad_clip_norm,
        value_grad_clip_norm=cfg.model_cfg.value_grad_clip_norm,
        reweight_w=cfg.model_cfg.reweight_w,
        reward_scale=cfg.model_cfg.reward_scale,
        reward_bias=cfg.model_cfg.reward_bias,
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
