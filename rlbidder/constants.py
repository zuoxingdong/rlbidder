# ============================================================================
# General Configuration
# ============================================================================
DEFAULT_SEED = 42
DEFAULT_NUM_EVAL_SEEDS = 3
DEFAULT_VAL_PERIODS: list[int] = [7, 8, 9, 10, 11, 12]

# ============================================================================
# Feature Configuration — derived from state_universe
# ============================================================================
from rlbidder.state_universe.config import DEFAULT_CONFIG  # noqa: E402
from rlbidder.state_universe.config import NUM_TICKS as NUM_TICKS  # noqa: E402

CAMPAIGN_KEYS = [
    "deliveryPeriodIndex",
    "advertiserNumber",
    "advertiserCategoryIndex",
    "budget",
    "CPAConstraint"
]
STATE_COLS = list(DEFAULT_CONFIG.all_columns)
STATE_UNIVERSE_COLS = tuple(DEFAULT_CONFIG.all_columns)

# ============================================================================
# Auction Simulation Configuration
# ============================================================================
MIN_REMAINING_BUDGET = 0.1
NUM_SLOTS_DEFAULT = 3
SLOT_EXPOSURE_COEFFS = (1.0, 0.8, 0.6)  # convert to np.array where needed
RESERVE_PV_PRICE = 0.01
MIN_NONZERO_BIDDERS = 2  # require at least this many nonzero bids for a valid auction

# ============================================================================
# DataFrame Column Names
# ============================================================================
TIME_STEP_COL = "timeStepIndex"
PV_INDEX_COL = "pvIndex"
STATE_ARRAY_COL = "state"
NEXT_STATE_ARRAY_COL = "next_state"
ACTION_COL = "action"
DONE_COL = "done"
REWARD_DENSE_COL = "reward_dense"
REWARD_SPARSE_COL = "reward_sparse"
CPA_COMPLIANCE_RATIO_COL = "cpa_compliance_ratio"
PACING_COMPLIANCE_RATIO_COL = "pacing_compliance_ratio"

# =========================================================================
# File naming conventions
# =========================================================================
TRAIN_FILE_PREFIX = "train-traj-"
TICK_FILE_PREFIX = "tick-"
RAW_TRAJ_FILE_GLOB = "autoBidding_aigb*.parquet"
PERIOD_FILE_PREFIX = "period-"
EVAL_FILE_PREFIX = "eval-"
TRAIN_PERIOD_FILE_PREFIX = "train-period-"
PROCESSED_SUBDIR = "processed"
SCALED_TRANSITIONS_SUBDIR = "scaled_transitions"

# ============================================================================
# Reward and Penalty Configuration
# ============================================================================
DEFAULT_PACING_PENALTY_ALPHA = 2.0  # Power-law exponent for terminal pacing penalty: (1 - gap)^alpha
DEFAULT_CPA_PENALTY_POWER = 2.0  # Power for CPA compliance penalty
