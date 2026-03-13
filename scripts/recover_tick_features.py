"""Recover per-tick features from raw trajectory parquet files.

The AuctionNet trajectory dataset stores an aggregated state vector where
features like ``avg_bid_all`` are cumulative means over previous ticks.
This script inverts those aggregations back to per-tick values so the
data can be fed into ``build_transition_dataset.py --mode=recovered_tick``
for RL transition construction.

Usage:
    uv run python scripts/recover_tick_features.py --data_dir=data
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import draccus
from rlbidder.constants import CAMPAIGN_KEYS
from rlbidder.data.io import display_file_summary
from rlbidder.data.preprocess import recover_tick_features
from rlbidder.utils import configure_logging

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


@dataclass
class Config:
    data_dir: Path = Path(__file__).parent.parent / "data"
    """Root data directory (expects raw/ subdirectory with trajectory parquet files)."""
    output_subdir: str = "recovered_ticks"
    """Subdirectory under data_dir for output tick-level parquet files."""
    fix_post_done: bool = True


@draccus.wrap()
def main(cfg: Config = Config()) -> None:
    raw_dir = cfg.data_dir / "raw"
    output_dir = cfg.data_dir / cfg.output_subdir

    recover_tick_features(
        raw_dir=raw_dir,
        output_dir=output_dir,
        campaign_keys=CAMPAIGN_KEYS,
        state_dim=16,  # original raw trajectory state vector length
        fix_post_done=cfg.fix_post_done,
    )

    display_file_summary(output_dir, "*.parquet", max_display=10)


if __name__ == "__main__":
    configure_logging(level=logging.DEBUG)
    main()
