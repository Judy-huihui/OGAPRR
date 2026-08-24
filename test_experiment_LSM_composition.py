import math
from pathlib import Path

import gurobipy as gp
import pandas as pd

from parameter import ParameterGenerator
from sequence import Sequence
from simulation import Simulation


NUM_RUNS = 20
BASE_SEED = 3123108012

# 固定物品类型总数 n=10，改变小、中、大物品类型数量
COMPOSITIONS = [
    (0, 0, 10),
    (1, 1, 8),
    (2, 2, 6),
    (3, 3, 4),
    (4, 4, 2),
    (5, 5, 0),
]

FIXED_PARAMS = {
    "num_resources": 20,
    "num_items": 10,
    "max_gamma": 0.8,
    "resource_crowd": 1,
    "degree": 5,
    "T": 10000,
    "total_arrival": 1,
}

# 你当前 ParameterGenerator 默认也是这个容量范围。
# np.random.randint(99, 100) 实际生成的容量全部为 99。
CAPACITY_RANGE = (99, 100)

RAW_OUTPUT = Path("result/item_composition_raw.csv")
SUMMARY_OUTPUT = Path("result/item_composition_summary.csv")


def build_size_range(params):
    """
    生成严格对应小、中、大分类边界的尺寸范围。

    np.random.randint(a, b) 的上界 b 不包含在内。
    当前资源容量固定为 99：
      small:  size < 99/3
      medium: 99/3 <= size < 99/2
      large:  size >= 99/2

    同时让大物品尺寸不超过 max_gamma * capacity。
    """
    capacity = CAPACITY_RANGE[0]

    small_low = max(1, math.ceil(capacity / 20))
    small_high = math.ceil(capacity / 3)

    medium_low = small_high
    medium_high = math.ceil(capacity / 2)

    large_low = medium_high
    large_high = math.floor(
        params["max_gamma"] * capacity
    ) + 1

    if large_high <= large_low:
        raise ValueError(
            "当前 max_gamma 过小，无法生成大物品。"
        )

    return [
        (small_low, small_high),
        (medium_low, medium_high),
        (large_low, large_high),
    ]


def get_cr_denominator(result):
    optimal_reward = float(result["optimal_reward"])
    optimal_upperbound = float(
        result.get("optimal_upperbound", 0.0)
    )

    if optimal_upperbound > 0:
        return min(optimal_reward, optimal_upperbound)

    return optimal_reward


def check_composition(parameter, expected_composition):
    """
    检查实际分类结果是否与指定的构成一致。

    classify_items() 是针对每种资源分别分类的，因此检查所有资源。
    """
    expected = tuple(expected_composition)

    for resource_idx in range(parameter.num_resources):
        actual = (
            len(parameter.small_items[resource_idx]),
            len(parameter.medium_items[resource_idx]),
            len(parameter.large_items[resource_idx]),
        )

        if actual != expected:
            raise RuntimeError(
                f"物品构成不一致："
                f"resource={resource_idx}, "
                f"expected={expected}, "
                f"actual={actual}, "
                f"sizes={parameter.sizes}"
            )


def run_once(iteration, seed, params, composition):
    if sum(composition) != params["num_items"]:
        raise ValueError(
            f"composition={composition} 的总和不是 "
            f"num_items={params['num_items']}"
        )

    parameter_gen = ParameterGenerator(
        num_resources=params["num_resources"],
        num_items=params["num_items"],
        seed=seed,
        max_gamma=params["max_gamma"],
        resource_crowd=params["resource_crowd"],
        degree=params["degree"],
        T=params["T"],
        total_arrival=params["total_arrival"],
    )

    parameter_gen.update_parameter_range(
        capacity_range=CAPACITY_RANGE,
        size_range=build_size_range(params),
    )

    generated_parameter, _ = parameter_gen.generate_parameter(
        set_ratio=list(composition),
        # 构成实验中，不强制必须存在 gamma=0.8 的物品。
        # 否则 (5, 4, 0) 会被强行变成存在大物品。
        enforce_max_gamma=False,
    )

    check_composition(
        generated_parameter,
        composition,
    )

    sequence = Sequence()

    # 这里使用 False，generate_sequence 才会真正设置 seed。
    sequence.generate_sequence(
        generated_parameter,
        _random=False,
        seed=seed,
    )

    simulation = Simulation(
        generated_parameter,
        sequence,
        calculate_upperbound=False,
        iteration=iteration,
    )

    simulation.run_simulation(
        estimate=False,
        real_size_duration=False,
    )
    simulation.calculate_measures()

    return generated_parameter, sequence, simulation.result


def main():
    print("Gurobi version:", gp.gurobi.version())

    raw_rows = []
    aggregate_stats = {}

    global_iteration = 0

    for composition_idx, composition in enumerate(COMPOSITIONS):
        n_small, n_medium, n_large = composition
        composition_label = (
            f"({n_small},{n_medium},{n_large})"
        )

        print(
            f"\n=== Composition {composition_label} ==="
        )

        for run_idx in range(NUM_RUNS):
            # 每种构成使用同一组 seed，
            # 便于进行更公平的配对比较。
            seed = BASE_SEED + run_idx

            print(
                f"composition={composition_label}, "
                f"run={run_idx + 1}/{NUM_RUNS}, "
                f"seed={seed}, "
                f"iteration={global_iteration}"
            )

            parameter, sequence, run_result = run_once(
                iteration=global_iteration,
                seed=seed,
                params=FIXED_PARAMS,
                composition=composition,
            )

            for algorithm, result in run_result.items():
                denominator = get_cr_denominator(result)
                reward = float(result["reward"])

                single_run_cr = (
                    reward / denominator
                    if denominator > 0
                    else 0.0
                )

                accepted_small = int(
                    result["accepted_items"][0]
                )
                accepted_medium = int(
                    result["accepted_items"][1]
                )
                accepted_large = int(
                    result["accepted_items"][2]
                )

                # 保存每次实验的原始数据
                raw_rows.append({
                    "composition": composition_label,
                    "n_small_types": n_small,
                    "n_medium_types": n_medium,
                    "n_large_types": n_large,
                    "run": run_idx,
                    "iteration": global_iteration,
                    "seed": seed,
                    "algorithm": algorithm,
                    "num_resources": parameter.num_resources,
                    "num_items": parameter.num_items,
                    "T": parameter.T,
                    "total_arrivals_rate":
                        parameter.total_arrivals,
                    "actual_arrival_count":
                        sequence.total_item,
                    "theoretical_gamma":
                        parameter.theoretical_gamma,
                    "resource_crowd":
                        parameter.resource_crowd,
                    "optimal_reward":
                        float(result["optimal_reward"]),
                    "cr_denominator": denominator,
                    "reward": reward,
                    "single_run_CR": single_run_cr,
                    "accepted_rate":
                        float(result["accepted"]),
                    "accepted_small": accepted_small,
                    "accepted_medium": accepted_medium,
                    "accepted_large": accepted_large,
                    "time_consumed":
                        float(result["time_consumed"]),
                })

                # 按 构成 + 算法 聚合
                key = (
                    n_small,
                    n_medium,
                    n_large,
                    algorithm,
                )

                if key not in aggregate_stats:
                    aggregate_stats[key] = {
                        "reward": 0.0,
                        "denominator": 0.0,
                        "accepted_small": 0,
                        "accepted_medium": 0,
                        "accepted_large": 0,
                        "arrival_count": 0,
                    }

                stats = aggregate_stats[key]
                stats["reward"] += reward
                stats["denominator"] += denominator
                stats["accepted_small"] += accepted_small
                stats["accepted_medium"] += accepted_medium
                stats["accepted_large"] += accepted_large
                stats["arrival_count"] += sequence.total_item

            global_iteration += 1

    # 每次运行直接覆盖旧文件，避免重复追加记录
    RAW_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(
        RAW_OUTPUT,
        index=False,
    )

    # 构造汇总结果
    summary_rows = []

    for key, stats in aggregate_stats.items():
        n_small, n_medium, n_large, algorithm = key

        total_accepted = (
            stats["accepted_small"]
            + stats["accepted_medium"]
            + stats["accepted_large"]
        )

        # 第一种平均 CR：
        # 所有运行的 reward 总和
        # 除以所有运行的 denominator 总和
        avg_cr = (
            stats["reward"] / stats["denominator"]
            if stats["denominator"] > 0
            else 0.0
        )

        summary_rows.append({
            "composition":
                f"({n_small},{n_medium},{n_large})",
            "n_small_types": n_small,
            "n_medium_types": n_medium,
            "n_large_types": n_large,
            "algorithm": algorithm,
            "num_runs": NUM_RUNS,
            "total_reward": stats["reward"],
            "total_cr_denominator":
                stats["denominator"],
            "avg_reward":
                stats["reward"] / NUM_RUNS,
            "avg_cr_denominator":
                stats["denominator"] / NUM_RUNS,
            "avg_CR": avg_cr,
            "small_accepted_ratio": (
                stats["accepted_small"] / total_accepted
                if total_accepted > 0
                else 0.0
            ),
            "medium_accepted_ratio": (
                stats["accepted_medium"] / total_accepted
                if total_accepted > 0
                else 0.0
            ),
            "large_accepted_ratio": (
                stats["accepted_large"] / total_accepted
                if total_accepted > 0
                else 0.0
            ),
            "total_accepted": total_accepted,
            "avg_arrival_count":
                stats["arrival_count"] / NUM_RUNS,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df.sort_values(
        by=[
            "n_small_types",
            "n_medium_types",
            "n_large_types",
            "algorithm",
        ]
    )

    summary_df.to_csv(
        SUMMARY_OUTPUT,
        index=False,
    )

    print(
        f"\nRaw results saved to {RAW_OUTPUT}"
    )
    print(
        f"Summary saved to {SUMMARY_OUTPUT}"
    )

    print("\n=== Average CR ===")
    print(
        summary_df[
            [
                "composition",
                "algorithm",
                "avg_CR",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
