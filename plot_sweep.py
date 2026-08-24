import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.ticker import MaxNLocator


SWEEP_FILES = {
    "max_gamma": "test_param_max_gamma_run.csv",
    "num_items": "test_param_num_items_run.csv",
    "degree": "test_param_degree_run.csv",
    "T": "test_param_T_run.csv",
    "resource_crowd": "test_param_resource_crowd_run.csv",
}

DEFAULT_ALGO_ORDER = [
    "greedy-bp",
    "lp",
    "/gamma-threshold",
    "large-small",
    "large-small-modified",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot algorithm performance under different parameter sweeps."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("result"),
        help="Directory containing sweep CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result") / "plots",
        help="Directory to save generated line plots.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="CR",
        choices=["CR", "avg_reward", "avg_accepted_rate"],
        help="Metric to plot on y-axis.",
    )
    return parser.parse_args()


def load_aggregated_data(csv_path, x_column, metric):
    df = pd.read_csv(csv_path)

    required_columns = {x_column, "algorithm", metric}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    df[x_column] = pd.to_numeric(df[x_column], errors="coerce")
    df[metric] = pd.to_numeric(df[metric], errors="coerce")
    df = df.dropna(subset=[x_column, "algorithm", metric])

    # 分组：计算均值、标准差、样本数（用于可能的标准误）
    grouped = (
        df.groupby([x_column, "algorithm"], as_index=False)[metric]
        .agg(mean='mean', std='std', count='count')
        .sort_values(by=[x_column, "algorithm"])
    )
    # 可选：添加标准误列（不必须，但保留）
    grouped['sem'] = grouped['std'] / np.sqrt(grouped['count'])
    return grouped


def plot_sweep(grouped_df, x_column, metric, output_path):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    present_algorithms = grouped_df["algorithm"].unique().tolist()
    algo_order = [a for a in DEFAULT_ALGO_ORDER if a in present_algorithms]
    for algo in present_algorithms:
        if algo not in algo_order:
            algo_order.append(algo)

    for algorithm in algo_order:
        sub = grouped_df[grouped_df["algorithm"] == algorithm].sort_values(by=x_column)
        # 绘制中心线
        ax.plot(
            sub[x_column],
            sub['mean'],
            marker='o',
            linewidth=2,
            markersize=4,
            label=algorithm,
        )
        # 添加标准差阴影（均值 ± std）
        # 如果 std 有缺失值（例如只有一个样本时），跳过阴影
        if sub['std'].notna().any():
            ax.fill_between(
                sub[x_column],
                sub['mean'] - sub['std'],
                sub['mean'] + sub['std'],
                alpha=0.2,
            )

    ax.set_title(f"{metric} vs {x_column}")
    ax.set_xlabel(x_column)
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.3)
    ax.legend()

    import matplotlib.ticker as ticker
    # 横坐标间隔
    if x_column == "num_items":
        ax.xaxis.set_major_locator(ticker.MultipleLocator(10))
    elif x_column == "degree":
        ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    elif x_column == "T":
        ax.xaxis.set_major_locator(ticker.MultipleLocator(2000))
    elif x_column == "max_gamma":
        ax.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
    elif x_column == "resource_crowd":
        ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
    # 纵坐标间隔
    if metric in ("CR", "avg_accepted_rate"):
        ax.yaxis.set_major_locator(ticker.MultipleLocator(0.05))
    elif metric == "avg_reward":
        ax.yaxis.set_major_locator(ticker.MultipleLocator(10))

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main(args=None):
    if args is None:
        args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    generated = 0
    for x_column, file_name in SWEEP_FILES.items():
        csv_path = args.input_dir / file_name
        if not csv_path.exists():
            print(f"[Skip] Not found: {csv_path}")
            continue

        grouped_df = load_aggregated_data(csv_path, x_column, args.metric)
        output_path = args.output_dir / f"{x_column}_{args.metric}.png"
        plot_sweep(grouped_df, x_column, args.metric, output_path)
        generated += 1
        print(f"[OK] Saved: {output_path}")

    if generated == 0:
        raise FileNotFoundError(
            f"No sweep CSVs found in {args.input_dir}. Expected files: {list(SWEEP_FILES.values())}"
        )


if __name__ == "__main__":
    from argparse import Namespace

    args = Namespace(
        input_dir=Path("result"),
        output_dir=Path("result"),
        metric="CR"
    )
    main(args)
