import inspect
import gymnasium as gym
import numpy as np
from lbforaging.foraging.environment import Action, ForagingEnv

MOVES = {
    Action.NORTH: (-1, 0),
    Action.SOUTH: (1, 0),
    Action.WEST: (0, -1),
    Action.EAST: (0, 1),
}


class ForagingDecompReward(ForagingEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        players=2,
        min_player_level=3,
        max_player_level=3,
        field_size=(6, 6),
        sight=6,
        max_episode_steps=50,
        force_coop=False,
        normalize_reward=False,
        step_penalty=0.01,
        collision_penalty=0.0,
        miscoordination_penalty=1.0,
        food_to_collect=None,
        vector_reward=False,
        channel_names=None,
        num_food_types=6,
        normalize_coordinates=True,
        normalize_levels=True,
        observe_agent_levels=False,
        flatten_obs=False,
        shuffle_entities=False,
        max_food=None,
        short_obs=False,
        ego_centric=True,
        **kwargs,
    ):
        self.food_items = []
        self.food_to_collect = food_to_collect
        self.vector_reward = vector_reward
        self.step_penalty = float(step_penalty) if step_penalty is not None else 0.0
        self.collision_penalty = float(collision_penalty) if collision_penalty is not None else 0.0
        self.miscoordination_penalty = float(miscoordination_penalty) if miscoordination_penalty is not None else 0.0

        # Channel mapping
        self.channel_names = list(channel_names) if channel_names is not None else []
        self.num_reward_channels = len(self.channel_names)
        self.channel_map = {name: i for i, name in enumerate(self.channel_names)}

        # Observation configuration
        self.num_food_types = num_food_types
        self.normalize_coordinates = normalize_coordinates
        self.normalize_levels = normalize_levels
        self.observe_agent_levels = observe_agent_levels
        self.flatten_obs = flatten_obs
        self.shuffle_entities = shuffle_entities
        self.short_obs = short_obs
        self.ego_centric = ego_centric

        # Dynamic token schema:
        #   short_obs=True  -> [x, y, food_level, agent_feat, is_self]   (dim = 5)
        #   short_obs=False -> [x, y, f1..fK,     agent_feat, is_self]   (dim = 2 + K + 2)
        self.food_dim = 1 if self.short_obs else self.num_food_types
        self.entity_dim = 2 + self.food_dim + 2

        # Resolve max_food consistently and prevent kwargs["max_num_food"] from overriding it
        kw_max_num_food = kwargs.pop("max_num_food", None)
        if max_food is not None:
            self.max_food = max_food
        elif kw_max_num_food is not None:
            self.max_food = kw_max_num_food
        else:
            self.max_food = getattr(self, "max_food", self.num_food_types)
        self.max_num_food = self.max_food

        env_kwargs = {
            "players": players,
            "min_player_level": min_player_level,
            "max_player_level": max_player_level,
            "field_size": field_size,
            "max_food": self.max_food,
            "max_num_food": self.max_food,
            "sight": sight,
            "max_episode_steps": max_episode_steps,
            "force_coop": force_coop,
            "normalize_reward": normalize_reward,
            **kwargs,
        }
        sig = inspect.signature(ForagingEnv.__init__)
        super().__init__(**{k: v for k, v in env_kwargs.items() if k in sig.parameters})

        # Defensive initialization
        self.observation_space = self._get_observation_space()
        self.episode_reward_vec = np.zeros((players, self.num_reward_channels), dtype=np.float32)
        for player in self.players:
            player.reward_vec = np.zeros(self.num_reward_channels, dtype=np.float32)

    def _normalize_position(self, pos, is_partial_obs=None):
        if not self.normalize_coordinates:
            return float(pos[0]), float(pos[1])

        use_neighborhood = self.ego_centric if is_partial_obs is None else is_partial_obs
        if use_neighborhood:
            denom_r = max(1, 2 * self.sight)
            denom_c = max(1, 2 * self.sight)
        else:
            denom_r = max(1, self.field_size[0] - 1)
            denom_c = max(1, self.field_size[1] - 1)

        return pos[0] / denom_r, pos[1] / denom_c

    def _get_entity_pos(self, viewer_pos, target_pos):
        """Returns (y, x) coordinates if visible, else None."""
        if self.ego_centric:
            dr = target_pos[0] - viewer_pos[0]
            dc = target_pos[1] - viewer_pos[1]
            if abs(dr) > self.sight or abs(dc) > self.sight:
                return None

            if self.normalize_coordinates:
                # Zero-centered relative offsets in [-1, 1] -> empty (0, 0) has zero directional pull
                denom_r = max(1, min(self.sight, self.field_size[0] - 1))
                denom_c = max(1, min(self.sight, self.field_size[1] - 1))
                return dr / denom_r, dc / denom_c
            else:
                # Exact original LBF neighborhood coordinates in [0, 2*sight]
                return float(dr + self.sight), float(dc + self.sight)

        if self.normalize_coordinates:
            return target_pos[0] / max(1, self.field_size[0] - 1), target_pos[1] / max(1, self.field_size[1] - 1)
        return float(target_pos[0]), float(target_pos[1])

    def _get_observation_space(self):
        num_players = len(self.players) if hasattr(self, "players") else 2
        max_food = getattr(self, "max_food", self.num_food_types)

        food_feat_dim = 1 if self.short_obs else self.num_food_types
        food_block_len = 2 + food_feat_dim
        player_block_len = 3 if self.observe_agent_levels else 2
        obs_dim = max_food * food_block_len + num_players * player_block_len

        food_specs = getattr(self, "food_specs", None)
        max_food_lvl = max(1.0, *(float(f["level"]) for f in food_specs)) if food_specs else float(self.num_food_types)
        max_agent_lvl = float(np.max(self.max_player_level))

        if self.ego_centric and self.normalize_coordinates:
            low, high = -1.0, 1.0
        elif not self.normalize_coordinates:
            low = -1.0
            high = float(max(2 * self.sight, max_food_lvl, max_agent_lvl))
        else:
            low, high = -1.0, 1.0

        agent_space = gym.spaces.Box(low=low, high=high, shape=(obs_dim,), dtype=np.float32)
        return gym.spaces.Tuple(tuple([agent_space] * num_players))

    def _make_gym_obs(self):
        observations = []

        food_feat_dim = 1 if self.short_obs else self.num_food_types
        food_block_len = 2 + food_feat_dim
        player_block_len = 3 if self.observe_agent_levels else 2
        obs_dim = self.max_food * food_block_len + len(self.players) * player_block_len

        empty_coord = 0.0 if (self.ego_centric and self.normalize_coordinates) else -1.0

        food_specs = getattr(self, "food_specs", None)
        if food_specs is not None:
            food_type_map = {f["type"]: i for i, f in enumerate(food_specs)}
            max_food_lvl = max(1.0, *(float(f["level"]) for f in food_specs))
        else:
            food_type_map = {name: i for i, name in enumerate(self.channel_names[: self.num_food_types])}
            max_food_lvl = max(1.0, float(self.num_food_types))
        max_agent_lvl = max(1.0, float(np.max(self.max_player_level)))

        # Sort active foods in grid (y, x) order, matching np.nonzero(observation.field) in original LBF
        active_foods = sorted(
            (f for f in self.food_items if f["active"]),
            key=lambda f: f["pos"],
        )

        for player in self.players:
            obs = np.zeros(obs_dim, dtype=np.float32)

            # 1. Pack visible active foods at the front, trailing empty slots get empty_coord (-1, -1)
            visible_foods = []
            for food in active_foods:
                pos = self._get_entity_pos(player.position, food["pos"])
                if pos is not None:
                    visible_foods.append((food, pos))

            for i in range(self.max_food):
                base = i * food_block_len
                if i < len(visible_foods):
                    food, pos = visible_foods[i]
                    obs[base], obs[base + 1] = pos
                    if self.short_obs:
                        f_lvl = float(food["level"])
                        obs[base + 2] = (f_lvl / max_food_lvl) if self.normalize_levels else f_lvl
                    else:
                        type_idx = food_type_map.get(food["type"], int(food["level"]) - 1)
                        if 0 <= type_idx < food_feat_dim:
                            obs[base + 2 + type_idx] = 1.0
                else:
                    obs[base] = empty_coord
                    obs[base + 1] = empty_coord

            # 2. Players (self ALWAYS first)
            ordered_players = [player] + [p for p in self.players if p != player]
            player_offset = self.max_food * food_block_len
            for i, other_agent in enumerate(ordered_players):
                base = player_offset + i * player_block_len
                pos = self._get_entity_pos(player.position, other_agent.position)
                if pos is not None:
                    obs[base], obs[base + 1] = pos
                    if self.observe_agent_levels:
                        lvl = float(np.squeeze(other_agent.level))
                        obs[base + 2] = (lvl / max_agent_lvl) if self.normalize_levels else lvl
                else:
                    obs[base] = empty_coord
                    obs[base + 1] = empty_coord

            observations.append(obs)

        return tuple(observations)

        return tuple(observations)
    def spawn_food(self, *args, **kwargs):
        """Intercepts base LBF spawn_food so super().reset() invokes our custom setup directly."""
        self._setup_food_items()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Enforce scalar int levels and initialize reward_vec on all players
        for i, player in enumerate(self.players):
            if hasattr(self.max_player_level, "__getitem__"):
                player.level = int(self.max_player_level[i])
            else:
                player.level = int(self.max_player_level)
            player.reward_vec = np.zeros(self.num_reward_channels, dtype=np.float32)

        self.episode_reward_vec = np.zeros((len(self.players), self.num_reward_channels), dtype=np.float32)
        self._game_over = False
        self._gen_valid_moves()

        info = {
            "reward_vec": [np.zeros(self.num_reward_channels, dtype=np.float32) for _ in self.players],
            "foods_collected": {f["type"]: not f["active"] for f in self.food_items},
            "num_foods_collected": 0,
        }
        return self._make_gym_obs(), info

    def _setup_food_items(self):
        """Implemented by child class."""
        pass

    def _reward_shape(self, r):
        return r if self.vector_reward else [float(p.reward) for p in self.players]

    def _calculate_food_reward(self, food, loading_players):
        return {p: float(food["level"]) / len(loading_players) for p in loading_players}

    def _calculate_failed_load_penalty(self, food, loading_players):
        return {}

    def step(self, actions):
        self.current_step += 1
        self._gen_valid_moves()
        player_to_idx = {p: i for i, p in enumerate(self.players)}

        # Robust action translation (handles integers, Enum instances, and numpy types)
        parsed_actions = []
        for p, a in zip(self.players, actions):
            a_int = a.value if hasattr(a, "value") else int(a)
            action_enum = Action(a_int) if Action(a_int) in self._valid_actions[p] else Action.NONE
            parsed_actions.append(action_enum)
        actions = parsed_actions

        # 1. Resolve Movements & Collisions (N-Agent Resolver)
        curr_pos = [p.position for p in self.players]
        new_pos = [
            (curr_pos[i][0] + MOVES.get(a, (0, 0))[0], curr_pos[i][1] + MOVES.get(a, (0, 0))[1])
            for i, a in enumerate(actions)
        ]
        collided_players = set()
        resolved = False

        while not resolved:
            resolved = True

            # Boundaries & Food Obstacles
            for i, (r, c) in enumerate(new_pos):
                if new_pos[i] != curr_pos[i]:
                    if not (0 <= r < self.rows and 0 <= c < self.cols) or self.field[r, c] > 0:
                        new_pos[i] = curr_pos[i]
                        resolved = False

            # Head-on Swaps
            for i in range(len(self.players)):
                for j in range(i + 1, len(self.players)):
                    if (
                        new_pos[i] != curr_pos[i]
                        and new_pos[j] != curr_pos[j]
                        and new_pos[i] == curr_pos[j]
                        and new_pos[j] == curr_pos[i]
                    ):
                        new_pos[i], new_pos[j] = curr_pos[i], curr_pos[j]
                        collided_players.update([i, j])
                        resolved = False

            # Same-Tile Contests
            dest_claims = {}
            for i, pos in enumerate(new_pos):
                if pos != curr_pos[i]:
                    dest_claims.setdefault(pos, []).append(i)

            for claimants in dest_claims.values():
                if len(claimants) > 1:
                    for i in claimants:
                        new_pos[i] = curr_pos[i]
                        collided_players.add(i)
                    resolved = False

            # Stationary Cascades
            stationary_cells = {curr_pos[i] for i, pos in enumerate(new_pos) if pos == curr_pos[i]}
            for i, pos in enumerate(new_pos):
                if pos != curr_pos[i] and pos in stationary_cells:
                    new_pos[i] = curr_pos[i]
                    collided_players.add(i)
                    resolved = False

        for p, pos, a in zip(self.players, new_pos, actions):
            p.position = pos
            p.history.append(a)

        # 2. Rewards Allocation
        rewards = [np.zeros(self.num_reward_channels, dtype=np.float32) for _ in self.players]

        col_ch = self.channel_map.get("collision_penalty")
        if col_ch is not None and self.collision_penalty > 0.0:
            for p_idx in collided_players:
                rewards[p_idx][col_ch] -= abs(self.collision_penalty)

        step_ch = self.channel_map.get("step_penalty")
        if step_ch is not None and self.step_penalty > 0.0:
            for r in rewards:
                r[step_ch] -= abs(self.step_penalty)

        # 3. Food Interactions
        for food in self.food_items:
            if not food["active"]:
                continue
            fr, fc = food["pos"]
            adj_players = self.adjacent_players(fr, fc)
            loaders = [p for p in adj_players if actions[player_to_idx[p]] == Action.LOAD]
            if not loaders:
                continue

            ch = self.channel_map[food["type"]]
            total_loaders_level = sum(int(np.squeeze(p.level)) for p in loaders)
            if total_loaders_level >= int(food["level"]):
                food["active"] = False
                self.field[fr, fc] = 0
                for p, val in self._calculate_food_reward(food, loaders).items():
                    rewards[player_to_idx[p]][ch] += val
            else:
                for p, val in self._calculate_failed_load_penalty(food, loaders).items():
                    rewards[player_to_idx[p]][ch] += val

        # 4. State & Termination
        for p_idx, p in enumerate(self.players):
            p.reward_vec = rewards[p_idx]
            p.reward = float(rewards[p_idx].sum())
            p.score += p.reward
            self.episode_reward_vec[p_idx] += rewards[p_idx]

        num_collected = sum(not f["active"] for f in self.food_items)
        target = min(self.food_to_collect, len(self.food_items)) if self.food_to_collect else len(self.food_items)
        terminated = bool(num_collected >= target or self.field.sum() == 0)
        truncated = bool(self.current_step >= self._max_episode_steps and not terminated)
        self._game_over = terminated or truncated

        self._gen_valid_moves()
        info = {
            "reward_vec": [r.copy() for r in rewards],
            "foods_collected": {f["type"]: not f["active"] for f in self.food_items},
            "num_foods_collected": num_collected,
        }
        if terminated or truncated:
            team_return = self.episode_reward_vec.sum(axis=0)
            for idx, val in enumerate(team_return):
                name = self.channel_names[idx] if self.channel_names else f"ch_{idx}"
                info[f"return_{name}"] = float(val)

        return self._make_gym_obs(), self._reward_shape(rewards), terminated, truncated, info