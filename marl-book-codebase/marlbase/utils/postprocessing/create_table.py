import ast
from pathlib import Path
import numpy as np
import pandas as pd
from marlbase.utils.postprocessing.runs_to_plot import RUNS_6foods, RUNS_3foods, RUNS_3foods_alt, RUNS_staghunt,RUNS_climbing, RUNS_transfer

# Update this to match your return column in results.csv
METRIC = "mean_episode_returns"


def parse_column_values(df, col_name):
    """Safely extracts and parses numerical or stringified array data from a column."""
    vals = []
    for val in df[col_name]:
        if isinstance(val, str):
            try:
                val = ast.literal_eval(val)
            except Exception:
                val = float(val)
        vals.append(val)
    arr = np.array(vals, dtype=float)

    # If multi-agent dimension exists (shape: checkpoints, agents), average across agents
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    # If multiple repetitions exist (shape: reps, checkpoints), average across reps
    if arr.ndim == 2:
        arr = arr.mean(axis=0)

    return arr


def load_returns(csv_path, metric_col=METRIC, load_std=True):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    is_sreward = "SReward" in str(csv_path) and "agent0/mean_episode_returns" in df.columns

    if is_sreward:
        agent_mean_cols = sorted(
            [c for c in df.columns if c.startswith("agent") and c.endswith("/mean_episode_returns")],
            key=lambda c: int(c.split("/")[0].replace("agent", "")),
        )
        means = sum(parse_column_values(df, c) for c in agent_mean_cols)

        stds = None
        if load_std:
            agent_std_cols = [c.replace("/mean_", "/std_") for c in agent_mean_cols]
            if all(c in df.columns for c in agent_std_cols):
                agent_stds = [parse_column_values(df, c) for c in agent_std_cols]
                # Combines independent agent stds via quadrature; use sum(agent_stds) if fully correlated
                stds = np.sqrt(sum(s ** 2 for s in agent_stds))
            else:
                print(f"Warning: per-agent std columns not found in {csv_path}. Skipping std.")
    else:
        if metric_col not in df.columns:
            raise KeyError(f"Metric '{metric_col}' not found in {csv_path}. Columns: {list(df.columns)}")
        means = parse_column_values(df, metric_col)

        stds = None
        if load_std:
            if metric_col.startswith("mean_"):
                std_col = metric_col.replace("mean_", "std_", 1)
            else:
                std_col = f"std_{metric_col}"

            if std_col in df.columns:
                stds = parse_column_values(df, std_col)
            else:
                print(f"Warning: '{std_col}' not found in {csv_path}. Skipping std.")

    if "environment_steps" in df.columns:
        x = df["environment_steps"].values[:len(means)]
    else:
        x = np.arange(1, len(means) + 1)

    return x, means, stds


def _infer_env_name(run_list, idx):
    """Infers a short environment label from the first run's path."""
    if not run_list:
        return f"Env_{idx + 1}"
    parts = Path(run_list[0]["path"]).parts
    # Expected layout: outputs/<pkg:EnvName>/<algo>/<timestamp>/results.csv
    env_part = parts[1] if len(parts) >= 2 and parts[0] == "outputs" else parts[0]
    env_part = env_part.split(":")[-1]
    return env_part.split("-")[0] if "-" in env_part else env_part


def _latex_escape(text):
    return str(text).replace("_", r"\_")


def create_result_table(
    runs,
    basis=0.10,
    env_names=None,
    metric_col=METRIC,
    decimals=2,
    output_dir="marlbase/utils/postprocessing/plots_n_tables",
    filename="results_table.tex",
    print_latex=True,
):
    """
    Creates a table of average episode return (+- average return std)
    over the last `basis` fraction of total environment steps per environment and algorithm,
    and saves it as a LaTeX-formatted .tex file.

    Args:
        runs: List of run lists (e.g. [RUNS_3foods, RUNS_6foods, RUNS_staghunt, RUNS_climbing])
              or a dict mapping environment names to run lists.
        basis: Fraction of total environment steps from the end to average over (0 < basis <= 1).
        env_names: Optional list of column names when `runs` is a list.
        metric_col: Metric column name passed to `load_returns`.
        decimals: Number of decimal places in formatted output.
        output_dir: Directory where the .tex file will be saved.
        filename: Output .tex filename.
        print_latex: If True, also prints the LaTeX table to stdout.

    Returns:
        pd.DataFrame with algorithms as rows and environments as columns.
    """
    if not (0.0 < basis <= 1.0):
        raise ValueError(f"`basis` must be in (0, 1], got {basis}.")

    if isinstance(runs, dict):
        env_items = list(runs.items())
    else:
        if env_names is None:
            env_names = [_infer_env_name(r, i) for i, r in enumerate(runs)]
        env_items = list(zip(env_names, runs))

    # Preserve algorithm order across environments
    algo_order = []
    for _, run_list in env_items:
        for run in run_list:
            if run["label"] not in algo_order:
                algo_order.append(run["label"])

    raw_means = pd.DataFrame(index=algo_order, columns=[name for name, _ in env_items], dtype=float)
    raw_stds = pd.DataFrame(index=algo_order, columns=[name for name, _ in env_items], dtype=float)
    table_df = pd.DataFrame(index=algo_order, columns=[name for name, _ in env_items], dtype=object)

    for env_name, run_list in env_items:
        for run in run_list:
            label = run["label"]
            path = run["path"]
            try:
                x, means, stds = load_returns(path, metric_col=metric_col, load_std=True)
            except FileNotFoundError:
                print(f"Warning: file not found '{path}'. Leaving {label} / {env_name} as N/A.")
                table_df.loc[label, env_name] = "N/A"
                continue

            x = np.asarray(x, dtype=float)
            means = np.asarray(means, dtype=float)
            order = np.argsort(x)
            x = x[order]
            means = means[order]
            if stds is not None:
                stds = np.asarray(stds, dtype=float)[order]

            # Include checkpoints in the last `basis` fraction of total environment steps
            cutoff = (1.0 - basis) * x.max()
            mask = x >= cutoff
            if not np.any(mask):
                mask[-1] = True

            avg_mean = float(np.nanmean(means[mask]))
            avg_std = float(np.nanmean(stds[mask])) if stds is not None else np.nan

            raw_means.loc[label, env_name] = avg_mean
            raw_stds.loc[label, env_name] = avg_std

            if np.isnan(avg_std):
                table_df.loc[label, env_name] = f"{avg_mean:.{decimals}f}"
            else:
                table_df.loc[label, env_name] = f"{avg_mean:.{decimals}f} ± {avg_std:.{decimals}f}"

    # Build LaTeX table
    col_spec = "l" + "c" * len(env_items)
    header = " & ".join(["Algorithm"] + [_latex_escape(name) for name, _ in env_items]) + r" \\"
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        rf"\caption{{Average episode return ($\pm$ std) over the final {int(round(basis * 100))}\% of environment steps.}}",
        r"\label{tab:results}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]

    best_per_env = raw_means.max(axis=0, skipna=True)
    for label in algo_order:
        row_cells = [_latex_escape(label)]
        for env_name, _ in env_items:
            m = raw_means.loc[label, env_name]
            s = raw_stds.loc[label, env_name]
            if pd.isna(m):
                row_cells.append("--")
            else:
                val_str = f"{m:.{decimals}f}" if pd.isna(s) else f"{m:.{decimals}f} $\\pm$ {s:.{decimals}f}"
                if not pd.isna(best_per_env[env_name]) and np.isclose(m, best_per_env[env_name]):
                    val_str = rf"\textbf{{{val_str}}}"
                row_cells.append(val_str)
        lines.append(" & ".join(row_cells) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    latex_str = "\n".join(lines)

    # Save .tex file
    output_path = Path(output_dir) / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(latex_str + "\n", encoding="utf-8")
    print(f"Saved LaTeX table to '{output_path}'.")

    if print_latex:
        print("\n" + latex_str)

    return table_df


if __name__ == "__main__":
    # Assumes RUNS_3foods, RUNS_6foods, RUNS_staghunt, RUNS_climbing are defined
    df_results = create_result_table(
        runs=[RUNS_3foods, RUNS_6foods, RUNS_staghunt, RUNS_climbing],
        basis=0.10,
        env_names=["3Foods", "6Foods", "StagHunt", "Climbing"],
    )
    print("\nFormatted table:")
    print(df_results.to_string())