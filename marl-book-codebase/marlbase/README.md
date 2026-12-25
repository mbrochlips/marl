# MAPPO-OT (`marlbase`)

Implementation of **MAPPO with Optimistic Targets (MAPPO-OT)** for cooperative MARL with decomposed rewards, built on top of the [MARL Book](https://www.marl-book.com) codebase (`marlbase`) using PyTorch, Gymnasium, and Hydra.

## Structure

- `decomp_ac/`: `MAPPOOTNetwork` (`model.py`) and training loop (`train.py`) for `MAPPO-OT-FC`, `MAPPO-OT-MC`, and `MAPPO-FC`
- `ac/`: `MAPPO` and `OptiMAPPO` baselines
- `utils/model_critics.py`: `FastChannelFiLMCritic` and `FastChannelMLPCritic`
- `utils/detectors.py`: `CoordinationDetector` and `DummyDetector`
- `utils/custom_envs/`: Custom LBF (`3Foods`, `6Foods`) and Matrix Games (`StagHunt`, `Climbing`)
- `utils/postprocessing/`: `plot_selected.py`, `create_table.py`, and `runs_to_plot`
- `configs/algorithm/`: Hydra configs (`mappo_ot_film`, `mappo_ot_mlp`, `mappo_dr_film`, `mappo`, `optimappo`)

## Setup

```sh
git clone https://github.com/mbrochlips/marl.git
cd marl/marl-book-codebase
pip install -r requirements.txt
pip install -e .
```

Make sure PyTorch and `lbforaging` are installed in your environment.

## Running Experiments

Run from inside `marlbase/` using Hydra:

```sh
cd marlbase

# MAPPO-OT-FC (decomposed reward env)
python run.py +algorithm=mappo_ot_film env.name="utils.custom_envs:3Foods-6x6-v0" env.time_limit=50

# MAPPO-OT-MC
python run.py +algorithm=mappo_ot_mlp env.name="utils.custom_envs:3Foods-6x6-v0" env.time_limit=50

# MAPPO-FC (ablation without CoordinationDetector)
python run.py +algorithm=mappo_dr_film env.name="utils.custom_envs:3Foods-6x6-v0" env.time_limit=50

# Baselines (scalar reward env)
python run.py +algorithm=mappo env.name="utils.custom_envs:3Foods-SReward-6x6-v0" env.time_limit=50
python run.py +algorithm=optimappo env.name="utils.custom_envs:3Foods-SReward-6x6-v0" env.time_limit=50

# Matrix games (e.g., Stag Hunt)
python run.py +algorithm=mappo_ot_film env.name="utils.custom_envs:StagHunt-v0"
```

Results and configs are logged to `outputs/{env_name}/{alg_name}/{timestamp}/results.csv`. Add `+logger=wandb` to log to Weights & Biases.

## Postprocessing

Configure the target run paths in `utils/postprocessing/runs_to_plot`, then generate plots and the LaTeX summary table:

```sh
python utils/postprocessing/plot_selected.py
python utils/postprocessing/create_table.py
```

## Attribution

Built on `marlbase` from:

```bibtex
@book{marl-book,
    author    = {Stefano V. Albrecht and Filippos Christianos and Lukas Sch{\"a}fer},
    title     = {Multi-Agent Reinforcement Learning: Foundations and Modern Approaches},
    publisher = {MIT Press},
    year      = {2024},
    url       = {https://www.marl-book.com}
}
```