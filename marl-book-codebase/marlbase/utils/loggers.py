import os
from datetime import timedelta
from hashlib import sha256
import json
import logging
import math
import time
from typing import Dict, List

import numpy as np
from omegaconf import DictConfig, OmegaConf
import pandas as pd


def squash_info(info):
    new_info = {}
    keys = set([k for i in info for k in i.keys()])
    keys.discard("TimeLimit.truncated")
    keys.discard("terminal_observation")
    for key in keys:
        values = [d[key] for d in info if key in d]
        if len(values) == 1:
            new_info[key] = values[0]
            continue

        if not values or isinstance(values[0], (dict, str)):
            continue

        mean = np.mean([np.array(v).sum() for v in values])
        std = np.std([np.array(v).sum() for v in values])

        split_key = key.rsplit("/", 1)
        mean_key = split_key[:]
        std_key = split_key[:]
        mean_key[-1] = "mean_" + mean_key[-1]
        std_key[-1] = "std_" + std_key[-1]

        new_info["/".join(mean_key)] = mean
        new_info["/".join(std_key)] = std
    return new_info


class Logger:
    def __init__(self, project_name, cfg: DictConfig) -> None:
        self.config_hash = sha256(
            json.dumps(
                {k: v for k, v in OmegaConf.to_container(cfg).items() if k != "seed"},
                sort_keys=True,
            ).encode("utf8")
        ).hexdigest()[-10:]

        self._total_steps = cfg.algorithm.total_steps
        self._start_time = time.time()
        self._prev_time = None
        self._prev_steps = (0, 0)  # steps (updates) and env_samples

    def log_metrics(self, metrics: List[Dict]): ...

    def print_progress(self, updates, steps, mean_returns, episodes, info_dict=None):
        self.info(f"Updates {updates}, Environment timesteps {steps}")

        time_now = time.time()

        elapsed_wallclock = time_now - self._prev_time[0] if self._prev_time else None
        elapsed_cpu = (
            time.process_time() - self._prev_time[1] if self._prev_time else None
        )
        elapsed_from_start = timedelta(seconds=math.ceil((time_now - self._start_time)))

        completed = steps / self._total_steps

        if elapsed_wallclock:
            ups = (updates - self._prev_steps[0]) / elapsed_wallclock
            fps = (steps - self._prev_steps[1]) / elapsed_wallclock
            self.info(f"UPS: {ups:.2f}, FPS: {fps:.2f} (wall time)")

            eta = elapsed_from_start * (1 - completed) / completed
            eta = timedelta(seconds=math.ceil(eta.total_seconds()))
            self.info(f"Elapsed Time: {elapsed_from_start}")
            self.info(f"Estim. Time Left: {eta}")

        self.info(f"Completed: {100*completed:.2f}%")

        self._prev_steps = (updates, steps)
        self._prev_time = time.time(), time.process_time()

        self.info(f"Last {episodes} episodes with mean returns: {mean_returns:.3f}")

        if info_dict is not None:
            # 1. Cleaned up Coordination Scores: [ch0: 1.000 | ch1: 0.000 | ...]
            coord_keys = [
                k for k in info_dict.keys()
                if ("coord" in k or "interaction" in k) and not k.startswith("std_")
            ]
            if coord_keys:
                scores_str = " | ".join([
                    f"{k.replace('mean_', '').replace('coordination_score_', '').replace('coordination_', '').replace('coord_score_',''):}: {info_dict[k]:.3f}"
                    for k in coord_keys
                ])
                self.info(f"Coor. Scores:  [{scores_str}]")

            # 2. Cleaned up Channel Returns: [ch0: 0.500 | ch1: 0.120 | ...]
            ret_keys = [
                k for k in info_dict.keys()
                if "return_" in k and not k.startswith("std_") and "episode_returns" not in k
            ]
            if ret_keys:
                rets_str = " | ".join([
                    f"{k.replace('mean_', '').replace('return_', '').replace('channel_', 'ch'):}: {info_dict[k]:.3f}"
                    for k in ret_keys
                ])
                self.info(f"Ch. Returns: [{rets_str}]")

        self.info("-------------------------------------------")

    def watch(self, model):
        self.debug(model)

    def debug(self, *args, **kwargs):
        return logging.debug(*args, **kwargs)

    def info(self, *args, **kwargs):
        return logging.info(*args, **kwargs)

    def warning(self, *args, **kwargs):
        return logging.warning(*args, **kwargs)

    def error(self, *args, **kwargs):
        return logging.error(*args, **kwargs)

    def critical(self, *args, **kwargs):
        return logging.critical(*args, **kwargs)

    def get_state(self):
        return None


class WandbLogger(Logger):
    def __init__(self, project_name, cfg: DictConfig) -> None:
        import wandb

        super().__init__(project_name, cfg)
        self._run = wandb.init(
            project=project_name,
            config=OmegaConf.to_container(cfg),
            monitor_gym=True,
            group=self.config_hash,
        )

    def log_metrics(self, metrics: List[Dict]):
        d = squash_info(metrics)
        self._run.log(d)

        self.print_progress(
            d["updates"],
            d["environment_steps"],
            d["mean_episode_returns"],
            len(metrics) - 1,
            d,
        )

    def watch(self, model):
        self.debug(model)
        self._run.watch(model)


class FileSystemLogger(Logger):
    def __init__(self, project_name, cfg):
        super().__init__(project_name, cfg)

        self.results_path = "results.csv"
        self.config_path = "config.yaml"
        with open(self.config_path, "w") as f:
            OmegaConf.save(cfg, f)

    def log_metrics(self, metrics):
        d = squash_info(metrics)
        new_row = pd.DataFrame.from_dict([d])

        # Safely align columns across runs/evaluations via outer concat
        if os.path.exists(self.results_path) and os.path.getsize(self.results_path) > 0:
            try:
                existing_df = pd.read_csv(self.results_path)
                combined_df = pd.concat([existing_df, new_row], ignore_index=True)
            except Exception:
                combined_df = new_row
        else:
            combined_df = new_row

        # Ensure environment_steps is always the first column
        cols = ["environment_steps"] + sorted([c for c in combined_df.columns if c != "environment_steps"])
        combined_df = combined_df[cols]
        combined_df.to_csv(self.results_path, index=False)

        # Safe fallback for mean returns display
        mean_ret = d.get("mean_episode_returns", d.get("episode_returns", 0.0))
        updates = d.get("updates", 0)
        env_steps = d.get("environment_steps", 0)

        self.print_progress(
            updates,
            env_steps,
            mean_ret,
            max(0, len(metrics) - 1),
            d,
        )

    def get_state(self):
        if not os.path.exists(self.results_path):
            return None
        df = pd.read_csv(self.results_path, index_col=0)
        return df
