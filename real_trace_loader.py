import numpy as np
import pandas as pd
from parameter import Parameter


def build_parameter_from_trace(
    csv_path,
    num_resources=10,
    capacity_cpu=64.0,
    degree=6,
    use_memory_as_size=False,
):
    df = pd.read_csv(csv_path).copy()

    # 清洗
    df = df.dropna(subset=["submit_time", "duration", "cpu", "memory", "kmeans_cluster"])
    df = df[df["duration"] > 0]
    df = df[df["cpu"] > 0]

    df = df.sort_values("submit_time").reset_index(drop=True)

    # cluster 作为 item_type
    df["item_type"] = df["kmeans_cluster"].astype(int)

    # 让 item_type 连续，从 0 开始
    cluster_ids = sorted(df["item_type"].unique().tolist())
    cluster_to_idx = {cid: idx for idx, cid in enumerate(cluster_ids)}
    df["item_type"] = df["item_type"].map(cluster_to_idx)

    grouped = df.groupby("item_type", sort=True)

    num_items = len(cluster_ids)

    # 时间窗口：真实 replay 的 horizon
    T = int(df["submit_time"].max() - df["submit_time"].min()) + 1

    # 每类统计值
    if use_memory_as_size:
        sizes = grouped["memory"].median().to_numpy(dtype=float)
        sizes = grouped["memory"].mean().to_numpy(dtype=float)
    else:
        sizes = grouped["cpu"].median().to_numpy(dtype=float)
        sizes = grouped["cpu"].mean().to_numpy(dtype=float)

    durations = grouped["duration"].median().round().astype(int).to_numpy()
    durations = grouped["duration"].mean().round().astype(int).to_numpy()

    counts = grouped.size().to_numpy(dtype=float)
    arrivals = counts / T
    arrivals = np.maximum(arrivals, 1e-8)

    # arrivals *= 10

    capacities = np.array([capacity_cpu] * num_resources, dtype=float)

    # 真实 trace 没有 profit，先定义一个简单可跑的版本
    # 你后面可按业务再换
    base_profit = durations * sizes
    # base_profit =  sizes

    profits = np.tile(base_profit, (num_resources, 1))

    rng = np.random.default_rng(42)

    # 给资源一点异质性
    profits = profits * rng.uniform(0.9, 1.1, size=profits.shape)

    # 每个 item 只连到 degree 个资源
    degree = min(degree, num_resources)
    for j in range(num_items):
        keep = rng.choice(num_resources, size=degree, replace=False)
        for i in range(num_resources):
            if i not in keep:
                profits[i, j] = 0.0
            if sizes[j] > 1/2 * capacities[i]:
                profits[i, j] *= 3.0
            elif sizes[j] > 1/3 * capacities[i]:
                profits[i, j] *= 1.5
            else:
                profits[i, j] /= 1

    profits = np.round(profits, 4)

    p = Parameter()
    p.T = T
    p.file = csv_path
    p.ratio = [0, 0, num_items]
    p.set_parameters(
        capacities=capacities,
        profits=profits,
        sizes=sizes,
        durations=durations,
        arrivals=arrivals,
        degree=degree,
    )

    return p, cluster_to_idx
