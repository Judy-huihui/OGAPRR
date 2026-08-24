import numpy as np
import pandas as pd
from parameter import Parameter

class Sequence:
    def __init__(self):
        self.arrival_time = []
        self.arrival_item = []
        self.arrival_size = []
        self.arrival_duration = []
        self.total_item = None

    def generate_sequence(self, parameter: Parameter, _random, seed = 3123108011):
        if not _random:
            np.random.seed(seed)
        # when _random is True we do not fix the seed so draws are random
        scale = 1 / sum(parameter.arrivals)
        t = np.round(np.random.exponential(scale=scale), 2)

        self.arrival_time = []
        self.arrival_item = []
        self.arrival_size = []
        self.arrival_duration = []

        while t < parameter.T:
            item_time = t
            item_type = np.random.choice(np.arange(parameter.num_items), p=parameter.arrivals * scale)

            self.arrival_item.append(item_type)
            self.arrival_time.append(item_time)

            # 随机模式下，仍然退回类别统计值
            self.arrival_size.append(parameter.sizes[item_type])
            self.arrival_duration.append(parameter.durations[item_type])

            exp_interval = np.round(np.random.exponential(scale=scale), 2)
            t = np.round(t + exp_interval, 2)

        self.total_item = len(self.arrival_item)

    def generate_sequence_from_trace(self, csv_path, cluster_to_idx=None, use_memory_as_size=False):
        df = pd.read_csv(csv_path).copy()
        df = df.dropna(subset=["submit_time", "kmeans_cluster", "duration", "cpu", "memory"])
        df = df[df["duration"] > 0]
        df = df[df["cpu"] > 0]
        df = df.sort_values("submit_time").reset_index(drop=True)

        start_time = df["submit_time"].min()
        df["arrival_time_norm"] = df["submit_time"] - start_time

        df["item_type"] = df["kmeans_cluster"].astype(int)
        if cluster_to_idx is not None:
            df["item_type"] = df["item_type"].map(cluster_to_idx)

        df = df.dropna(subset=["item_type"]).copy()
        df["item_type"] = df["item_type"].astype(int)

        grouped = df.groupby("item_type", sort=True)
        if use_memory_as_size:
            # size_median = grouped["memory"].median()
            size_median = grouped["memory"].mean()
            # df["job_size"] = df["memory"].astype(float)
        else:
            # size_median = grouped["cpu"].median()
            size_median = grouped["cpu"].mean()
            # df["job_size"] = df["cpu"].astype(float)
        # duration_median = grouped["duration"].median().round().astype(int)
        duration_median = grouped["duration"].mean().round().astype(int)
        # df["job_duration"] = df["duration"].round().astype(int)

        df["job_size"] = df["item_type"].map(size_median).astype(float)
        df["job_duration"] = df["item_type"].map(duration_median).astype(int)

        self.arrival_time = df["arrival_time_norm"].astype(float).tolist()
        self.arrival_item = df["item_type"].astype(int).tolist()
        self.arrival_size = df["job_size"].astype(float).tolist()
        self.arrival_duration = df["job_duration"].astype(int).tolist()
        self.total_item = len(self.arrival_item)
