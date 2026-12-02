import numpy as np
import gymnasium as gym


MATRIX_PRESETS = {
    # ------------------------------------------------------------------
    # Stag Hunt (2 actions: 0 = Stag, 1 = Hare; 2 channels: stag, hare)
    # Scalar sum:
    #   (Stag, Stag) -> (4, 4)   |  (Stag, Hare) -> (0, 3)
    #   (Hare, Stag) -> (3, 0)   |  (Hare, Hare) -> (3, 3)
    # ------------------------------------------------------------------
    "stag_hunt": {
        "payoff_matrix": [
            [
                [[2.0, 0.0], [2.0, 0.0]],   # (Stag, Stag)
                [[0.0, 0.0], [0.0, 1.0]],   # (Stag, Hare)
            ],
            [
                [[0.0, 1.0], [0.0, 0.0]],   # (Hare, Stag)
                [[0.0, 1.0], [0.0, 1.0]],   # (Hare, Hare)
            ],
        ],
        "channel_names": ["stag", "hare"],
        "ep_length": 1,
    },

    # ------------------------------------------------------------------
    # Climbing Game (3 actions: 0, 1, 2; 3 channels: peak_11, peak_7, peak_5)
    # Scalar sum (Claus & Boutilier, 1998):
    #   [[ 11, -30,  0],
    #    [-30,   7,  6],
    #    [  0,   0,  5]]
    # ------------------------------------------------------------------
    "climbing": {
        "payoff_matrix": [
            # Row 0 (Agent 0 picks action 0)
            [
                [[11.0, 0.0, 0.0], [11.0, 0.0, 0.0]],     # (0, 0) -> (11, 11)
                [[-30.0, 0.0, 0.0], [0.0, -30.0, 0.0]],   # (0, 1) -> (-30, -30)
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],       # (0, 2) -> (0, 0)
            ],
            # Row 1 (Agent 0 picks action 1)
            [
                [[0.0, -30.0, 0.0], [-30.0, 0.0, 0.0]],   # (1, 0) -> (-30, -30)
                [[0.0, 7.0, 0.0], [0.0, 7.0, 0.0]],       # (1, 1) -> (7, 7)
                [[0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],       # (1, 2) -> (6, 6)
            ],
            # Row 2 (Agent 0 picks action 2)
            [
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],       # (2, 0) -> (0, 0)
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],       # (2, 1) -> (0, 0)
                [[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]],       # (2, 2) -> (5, 5)
            ],
        ],
        "channel_names": ["peak_11", "peak_7", "peak_5"],
        "ep_length": 1,
    },
}


class MatrixGame(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        payoff_matrix=None,
        ep_length=1,
        game_preset=None,
        vector_reward=False,
        channel_names=None,
        render_mode=None,
        **kwargs,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.vector_reward = vector_reward

        if payoff_matrix is None:
            if game_preset is not None and game_preset in MATRIX_PRESETS:
                preset = MATRIX_PRESETS[game_preset]
                payoff_matrix = preset["payoff_matrix"]
                ep_length = preset.get("ep_length", ep_length)
                if channel_names is None:
                    channel_names = preset.get("channel_names")
            else:
                raise ValueError(
                    f"Provide `payoff_matrix` or a valid `game_preset`. Available: {list(MATRIX_PRESETS.keys())}"
                )

        self.payoff = np.asarray(payoff_matrix, dtype=np.float32)
        if self.payoff.ndim not in (3, 4):
            raise ValueError(
                f"Expected payoff_matrix of shape (A1, A2, 2) or (A1, A2, 2, C), got {self.payoff.shape}"
            )

        self.n_agents = 2
        n_actions_1, n_actions_2 = self.payoff.shape[:2]
        assert self.payoff.shape[2] == self.n_agents, "3rd dimension must equal n_agents=2"

        self.num_reward_channels = self.payoff.shape[3] if self.payoff.ndim == 4 else 1
        self.channel_names = (
            list(channel_names)
            if channel_names is not None
            else [f"ch_{i}" for i in range(self.num_reward_channels)]
        )

        self.observation_space = gym.spaces.Tuple(
            [gym.spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32) for _ in range(self.n_agents)]
        )
        self.action_space = gym.spaces.Tuple([gym.spaces.Discrete(n_actions_1), gym.spaces.Discrete(n_actions_2)])
        self.ep_length = int(ep_length)
        self.last_actions = None
        self.t = 0
        self.episode_reward_vec = np.zeros((self.n_agents, self.num_reward_channels), dtype=np.float32)

    def _get_obs(self):
        obs = np.ones(1, dtype=np.float32)
        return (obs.copy(), obs.copy())

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.last_actions = None
        self.episode_reward_vec = np.zeros((self.n_agents, self.num_reward_channels), dtype=np.float32)
        info = {
            "reward_vec": [np.zeros(self.num_reward_channels, dtype=np.float32) for _ in range(self.n_agents)]
        }
        return self._get_obs(), info

    def step(self, actions):
        assert len(actions) == self.n_agents, f"Expected {self.n_agents} actions, got {len(actions)}"
        a0, a1 = int(actions[0]), int(actions[1])
        self.t += 1
        self.last_actions = (a0, a1)

        raw = self.payoff[a0, a1]  # (2,) or (2, C)
        if self.payoff.ndim == 4:
            reward_vec = [raw[i].copy() for i in range(self.n_agents)]
            rewards = reward_vec if self.vector_reward else [float(raw[i].sum()) for i in range(self.n_agents)]
        else:
            reward_vec = [np.array([raw[i]], dtype=np.float32) for i in range(self.n_agents)]
            rewards = reward_vec if self.vector_reward else [float(raw[i]) for i in range(self.n_agents)]

        for i in range(self.n_agents):
            self.episode_reward_vec[i] += reward_vec[i]

        terminated = bool(self.t >= self.ep_length)
        truncated = False

        info = {"reward_vec": [r.copy() for r in reward_vec]}
        if terminated or truncated:
            team_return = self.episode_reward_vec.sum(axis=0)
            for idx, val in enumerate(team_return):
                info[f"return_{self.channel_names[idx]}"] = float(val)

        return self._get_obs(), rewards, terminated, truncated, info

    def render(self, mode=None):
        mode = mode or self.render_mode or "human"
        if mode == "rgb_array":
            n_a1, n_a2 = self.payoff.shape[:2]
            cell = 64  # keeps 128x128 (2x2) and 192x192 (3x3) divisible by 16 for mp4
            img = np.full((n_a1 * cell, n_a2 * cell, 3), 240, dtype=np.uint8)

            # Highlight last played joint action (a0, a1)
            if self.last_actions is not None:
                a0, a1 = self.last_actions
                val = float(self.payoff[a0, a1].sum())
                color = [70, 200, 90] if val > 0 else ([220, 70, 70] if val < 0 else [80, 140, 220])
                img[a0 * cell : (a0 + 1) * cell, a1 * cell : (a1 + 1) * cell] = color

            # Draw grid lines
            for r in range(n_a1 + 1):
                y = min(r * cell, n_a1 * cell - 2)
                img[y : y + 2, :] = 60
            for c in range(n_a2 + 1):
                x = min(c * cell, n_a2 * cell - 2)
                img[:, x : x + 2] = 60
            return img

        print(f"Step {self.t} - actions: {self.last_actions}")


def create_matrix_game(payoff_matrix, ep_length=1, **kwargs):
    return MatrixGame(payoff_matrix=payoff_matrix, ep_length=ep_length, **kwargs)