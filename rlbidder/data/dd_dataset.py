import logging

import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset

from rlbidder.state_universe.config import DEFAULT_CONFIG
from rlbidder.state_universe.specs import get_state_spec

logger = logging.getLogger(__name__)


def right_zero_pad(arr: np.ndarray, pad_to: int) -> np.ndarray:
    pad_width = pad_to - arr.shape[0]
    if pad_width <= 0:
        return arr
    return np.pad(arr, ((0, pad_width), (0, 0)), mode="constant", constant_values=0.0)


def minmax_normalize_states(states: np.ndarray, S_min: np.ndarray, S_max: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    den = np.maximum(S_max - S_min, eps)
    normalized_states = 2.0 * ((states - S_min) / den) - 1.0
    return normalized_states.astype(np.float32)


class DDDataset(Dataset):
    """
    Diffuser dataset aligned with the original AIGB training loop:
      - Loads trajectories (variable length) from trajectories.npz
      - Right-pads to seq_len and returns boolean masks
      - Optionally minmax-normalizes states to [-1, 1]
      - Provides episode-level scalar return in [0, 1], matching 'score' via CPA-penalized RTG

    Output sample (per __getitem__):
      states: (L, S) float32
      actions: (L, 1) float32
      returns: (1,) float32  # scalar in [0, 1]
      mask: (L,) bool
    """

    def __init__(
        self,
        traj_path: str,
        seq_len: int,
        normalize_states: bool = True,
        eps: float = 1e-6,
        state_spec_name: str | None = None,
    ) -> None:
        self.seq_len = int(seq_len)
        self.normalize_states = normalize_states
        self.eps = float(eps)
        self.state_spec_name = state_spec_name

        data = np.load(traj_path, allow_pickle=True)

        # Optionally slice states by state spec (e.g. auctionnet_16)
        if state_spec_name is not None:
            spec = get_state_spec(state_spec_name)
            indices = np.array(spec.indices_in(DEFAULT_CONFIG))
            raw_states = [
                s.astype(np.float32)[:, indices]
                for s in data["states"]
            ]
        else:
            raw_states = [s.astype(np.float32) for s in data["states"]]

        # Compute global min/max for state normalization
        all_states = np.concatenate(raw_states, axis=0)
        self.S_min = all_states.min(axis=0).astype(np.float32)
        self.S_max = all_states.max(axis=0).astype(np.float32)

        # Normalize states (optional) and right-pad with zeros to seq_len
        if self.normalize_states:
            self.states = np.array(
                [
                    right_zero_pad(minmax_normalize_states(states, self.S_min, self.S_max, self.eps), pad_to=self.seq_len)
                    for states in tqdm(raw_states, desc="Normalizing states")
                ],
                dtype=np.float32,
            )
        else:
            self.states = np.array(
                [
                    right_zero_pad(states, pad_to=self.seq_len)
                    for states in tqdm(raw_states, desc="Right-padding states")
                ],
                dtype=np.float32,
            )

        # Convert actions to numpy arrays and right-pad with zeros to seq_len
        self.actions = np.array(
            [
                right_zero_pad(action[:, None].astype(np.float32), pad_to=self.seq_len)
                for action in tqdm(data["actions"], desc="Right-padding actions")
            ],
            dtype=np.float32,
        )

        # Episode-level CPA-penalized return: terminal_penalty * total_reward.
        # Per-step penalties (rtg[0] = sum_t penalty_t * r_t) over-penalize early
        # CPA violations that the agent corrects later. Using the terminal timestep's
        # penalty (episode final CPA outcome) and total unpenalized reward correctly
        # reflects whether the trajectory ultimately respected the constraint.
        terminal_penalties = np.array(
            [float(p[-1]) for p in data["penalties"]], dtype=np.float32
        )
        total_rewards = np.array(
            [r.sum() for r in data["rewards"]], dtype=np.float32
        )
        returns = terminal_penalties * total_rewards
        # Percentile-anchored normalization: scale so P5→0, P95→1, NO clipping.
        # The bulk of data falls in [0, 1]; tails extend naturally beyond
        # (bottom 5% → small negatives, top 5% → values above 1.0).
        # This preserves full differentiation at all quality levels — the model
        # can distinguish P96 from P99 trajectories (unlike clipping where both=1.0).
        # The return MLP embedding handles unbounded inputs fine (no sigmoid/clamp).
        self.R_low = float(np.percentile(returns, 5))
        self.R_high = float(np.percentile(returns, 95))
        denR = max(self.R_high - self.R_low, self.eps)
        self.returns_norm = ((returns - self.R_low) / denR).astype(np.float32)
        self.R_min = float(returns.min())
        self.R_max = float(returns.max())

        self.traj_lens = data["traj_lens"].astype(np.int32)

        # create boolean masks with shape (num_traj, seq_len), valid = True, padding = False
        self.masks = np.zeros((len(self.traj_lens), self.seq_len), dtype=bool)
        for i in range(len(self.traj_lens)):
            self.masks[i, : self.traj_lens[i]] = True

        # https://github.com/kzl/decision-transformer/blob/e2d82e68f330c00f763507b3b01d774740bee53f/gym/experiment.py#L116 # noqa
        self.sample_prob = self.traj_lens / self.traj_lens.sum()

        # Score RTGs: per-timestep score-to-go (same computation as TrajDataset)
        self.score_rtgs = self._compute_score_rtgs(data)

    @staticmethod
    def _compute_score_rtgs(data) -> np.ndarray:
        """Episode score-to-go: r_t = S_T - S_{t-1} where S_t = P_t * R_t.

        P_t = running CPA compliance penalty at step t.
        R_t = cumulative raw reward from step 0 to t.
        """
        raw_rewards = data["rewards_raw"]
        penalties = data["penalties"]
        seq_len = data["traj_lens"].max()
        n_traj = len(raw_rewards)

        score_rtgs = np.zeros((n_traj, int(seq_len)), dtype=np.float32)
        max_scores = np.empty(n_traj, dtype=np.float32)
        for i, (rewards, pens) in enumerate(zip(raw_rewards, penalties)):
            R_t = np.cumsum(rewards)
            S_t = pens * R_t
            S_prev = np.concatenate([[0.0], S_t[:-1]])
            rtg = (S_t[-1] - S_prev).astype(np.float32)
            score_rtgs[i, :len(rtg)] = rtg
            max_scores[i] = rtg[0]

        logger.info(
            "Score RTG (suggested rtg_scale) P90: %.4f, P99: %.4f",
            float(np.percentile(max_scores, 90)),
            float(np.percentile(max_scores, 99)),
        )
        return score_rtgs

    def __len__(self) -> int:
        # Sample by trajectory, like DT dataset
        return len(self.traj_lens)

    def __getitem__(self, traj_idx) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = traj_idx
        s = self.states[idx].astype(np.float32)              # (L, S)
        a = self.actions[idx].astype(np.float32)             # (L, 1)
        mask = self.masks[idx].astype(bool)                  # (L,)
        ret = self.returns_norm[idx].astype(np.float32)      # scalar
        srtg = self.score_rtgs[idx].astype(np.float32)       # (L,)
        return s, a, ret, mask, srtg
