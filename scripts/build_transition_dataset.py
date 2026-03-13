import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import draccus
from rlbidder.constants import CAMPAIGN_KEYS, NUM_TICKS
from rlbidder.data.io import display_file_summary
from rlbidder.data.preprocess import (
    create_training_data_for_all_periods,
    create_training_data_for_all_trajectories,
    create_training_data_from_recovered_ticks,
)
from rlbidder.utils import configure_logging

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


@dataclass
class Config:
    data_dir: Path = Path(__file__).parent.parent / "data"
    mode: Literal["period", "trajectory", "recovered_tick"] = "recovered_tick"
    fix_post_done: bool = True
    tick_subdir: str = "recovered_ticks"
    """Subdirectory under data_dir containing tick-*.parquet (for mode=recovered_tick)."""


@draccus.wrap()
def main(cfg: Config = Config()) -> None:
    if cfg.mode == "period":
        create_training_data_for_all_periods(
            cfg.data_dir / "raw",
            cfg.data_dir / "processed",
            CAMPAIGN_KEYS,
            timeStepIndexNum=NUM_TICKS,
        )
    elif cfg.mode == "trajectory":
        logger.warning(
            "Trajectory mode is deprecated. Use mode='recovered_tick' for "
            "canonical state_universe ordering."
        )
        create_training_data_for_all_trajectories(
            cfg.data_dir / "raw",
            cfg.data_dir / "processed",
            campaign_keys=CAMPAIGN_KEYS,
            state_dim=16,
            fix_post_done=cfg.fix_post_done,
        )
    elif cfg.mode == "recovered_tick":
        create_training_data_from_recovered_ticks(
            tick_dir=cfg.data_dir / cfg.tick_subdir,
            processed_dir=cfg.data_dir / "processed",
            campaign_keys=CAMPAIGN_KEYS,
            state_cols=[],
        )
    else:
        logger.error("Unknown mode: %s. Choose 'period', 'trajectory', or 'recovered_tick'.", cfg.mode)
        return

    processed_dir = cfg.data_dir / "processed"
    display_file_summary(processed_dir, "*.parquet", max_display=10)


if __name__ == "__main__":
    configure_logging(level=logging.DEBUG)
    main()
