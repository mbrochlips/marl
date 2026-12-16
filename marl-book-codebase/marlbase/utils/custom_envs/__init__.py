# File: __init__.py

import gymnasium as gym
from marlbase.utils.custom_envs.foraging_nfoods import ForagingNFoods
from marlbase.utils.custom_envs.foraging_sixfoods import ForagingSixFoods

__all__ = ["ForagingNFoods", "ForagingSixFoods"]

ENTRY_nfoods = "marlbase.utils.custom_envs.foraging_nfoods:ForagingNFoods"
ENTRY_sixfoods = "marlbase.utils.custom_envs.foraging_sixfoods:ForagingSixFoods"
ENTRY_standard = "marlbase.utils.custom_envs.foraging_standard:ForagingDecompRewardStandard"

# Remember to set the observation config in ForagingSixFoods
shortobs = False

gym.register(
    id="6Foods-6x6-v0",
    entry_point=ENTRY_sixfoods,
    disable_env_checker=True,
    kwargs={
        "food_preset": "ALL",
        "players": 2,
        "min_player_level": 3,
        "max_player_level": 3,
        "min_food_level": 1,
        "max_food_level": 6,
        "max_num_food": 6,
        "num_food_types": 6,
        "field_size": (6, 6),
        "sight": 8,
        "max_episode_steps": 50,
        "force_coop": False,
        "step_penalty": 0.01,
        "miscoordination_penalty": 0.2,
        "collision_penalty": 0.0, # removed
        "food_to_collect": 2,
        "vector_reward": True,
        "min_food_dist": 2,
        "normalize_coordinates": False, 
        "observe_agent_levels": shortobs,
        "flatten_obs": True,
        "num_spawn_foods": 3,
        "short_obs": shortobs,
    },
)

gym.register(
    id="6Foods-SReward-6x6-v0",
    entry_point=ENTRY_sixfoods,
    disable_env_checker=True,
    kwargs={
        "food_preset": "ALL",
        "players": 2,
        "min_player_level": 3,
        "max_player_level": 3,
        "min_food_level": 1,
        "max_food_level": 6,
        "max_num_food": 6,
        "num_food_types": 6,
        "field_size": (6, 6),
        "sight": 8,
        "max_episode_steps": 50,
        "force_coop": False,
        "step_penalty": 0.01,
        "miscoordination_penalty": 0.2,
        "collision_penalty": 0.0, # removed
        "food_to_collect": 2,
        "vector_reward": False,
        "min_food_dist": 2,
        "normalize_coordinates": False, 
        "observe_agent_levels": shortobs,
        "flatten_obs": True,
        "num_spawn_foods": 3,
        "short_obs": shortobs,
    },
)

######################

gym.register(
    id="3Foods-6x6-v0",
    entry_point=ENTRY_sixfoods,
    disable_env_checker=True,
    kwargs={
        "food_preset": "3foods",
        "players": 2,
        "min_player_level": 3,
        "max_player_level": 3,
        "min_food_level": 1,
        "max_food_level": 6,
        "max_num_food": 3,
        "num_food_types": 3,
        "field_size": (6, 6),
        "sight": 8,
        "max_episode_steps": 50,
        "force_coop": False,
        "step_penalty": 0.01,
        "miscoordination_penalty": 0.2,
        "collision_penalty": 0.0, # removed
        "food_to_collect": 2,
        "vector_reward": True,
        "min_food_dist": 2,
        "normalize_coordinates": False, 
        "observe_agent_levels": shortobs,
        "flatten_obs": True,
        "num_spawn_foods": 3,
        "short_obs": shortobs,
    },
)

gym.register(
    id="3Foods-alt-6x6-v0",
    entry_point=ENTRY_sixfoods,
    disable_env_checker=True,
    kwargs={
        "food_preset": "3foods_alt",
        "players": 2,
        "min_player_level": 3,
        "max_player_level": 3,
        "min_food_level": 1,
        "max_food_level": 6,
        "max_num_food": 3,
        "num_food_types": 3,
        "field_size": (6, 6),
        "sight": 8,
        "max_episode_steps": 50,
        "force_coop": False,
        "step_penalty": 0.01,
        "miscoordination_penalty": 0.2,
        "collision_penalty": 0.0, # removed
        "food_to_collect": 2,
        "vector_reward": True,
        "min_food_dist": 2,
        "normalize_coordinates": False, 
        "observe_agent_levels": shortobs,
        "flatten_obs": True,
        "num_spawn_foods": 3,
        "short_obs": shortobs,
    },
)

gym.register(
    id="3Foods-SReward-6x6-v0",
    entry_point=ENTRY_sixfoods,
    disable_env_checker=True,
    kwargs={
        "food_preset": "3foods",
        "players": 2,
        "min_player_level": 3,
        "max_player_level": 3,
        "min_food_level": 1,
        "max_food_level": 6,
        "max_num_food": 6,
        "field_size": (6, 6),
        "sight": 8,
        "max_episode_steps": 50,
        "force_coop": False,
        "step_penalty": 0.01,
        "miscoordination_penalty": 0.2,
        "collision_penalty": 0.0,
        "food_to_collect": 2,
        "vector_reward": False, #
        "min_food_dist": 2,
        "normalize_coordinates": False, 
        "observe_agent_levels": shortobs,
        "flatten_obs": True,
        "num_spawn_foods": 3,
        "short_obs": shortobs,
    },
)
# ================================================================ # 

ENTRY_matrix = "marlbase.utils.custom_envs.matrix_game:MatrixGame"

gym.register(
    id="StagHunt-v0",
    entry_point=ENTRY_matrix,
    disable_env_checker=True,
    kwargs={"game_preset": "stag_hunt", "ep_length": 25, "vector_reward": True},
)

gym.register(
    id="StagHunt-SReward-v0",
    entry_point=ENTRY_matrix,
    disable_env_checker=True,
    kwargs={"game_preset": "stag_hunt", "ep_length": 25, "vector_reward": False},
)

gym.register(
    id="Climbing-v0",
    entry_point=ENTRY_matrix,
    disable_env_checker=True,
    kwargs={"game_preset": "climbing", "ep_length": 25, "vector_reward": True},
)

gym.register(
    id="Climbing-SReward-v0",
    entry_point=ENTRY_matrix,
    disable_env_checker=True,
    kwargs={"game_preset": "climbing", "ep_length": 25, "vector_reward": False},
)