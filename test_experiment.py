import gurobipy as gp
import pandas as pd
from pathlib import Path
from parameter import ParameterGenerator
from sequence import Sequence
from simulation import Simulation

import secrets
import numpy as np


NUM_RUNS = 20
BASE_SEED = 3123108012
RATIO = [1, 1, 1]




FIXED_PARAMS = {
    "num_resources": 20,
    "num_items": 10,
    "max_gamma": 0.8,
    "resource_crowd": 1,
    "degree": 5,
    "T": 10000,
    "total_arrival": 1,
}


SCAN_DEFINITIONS = {
    # "max_gamma": {
    #     "start": 0.2,
    #     "stop": 0.9,
    #     "step": 0.1,
    #     "csv": "test_param_max_gamma_run.csv",
    # },
    # "num_items": {
    #     "start": 6,
    #     "stop": 18,
    #     "step": 3,
    #     "csv": "test_param_num_items_run.csv",
    # },
#     "degree": {
#           "start": 2, 
#           "stop": 10, 
#           "step": 2, 
#           "csv": "test_param_degree_run.csv"},
    # "T": {
    #       "start": 500, 
    #       "stop": 20000, 
    #       "step": 500, 
    #       "csv": "test_param_T_run.csv"},
    "resource_crowd": {
        "start": 0.5,
        "stop": 2.5,
        "step": 0.5,
        "csv": "test_param_resource_crowd_run.csv",
    },
}


def build_scan_values(start, stop, step):
    values = []
    current = start
    while current <= stop + 1e-9:
        if isinstance(start, int) and isinstance(stop, int) and isinstance(step, int):
            values.append(int(current))
        else:
            values.append(round(current, 10))
        current += step
    return values


def run_once(iteration, seed, params, csv_name, algorithm_run_seed, ratio=None, enforce_max_gamma=True):
    if ratio is None:
        ratio = RATIO
    # 1. 固定 parameter 的随机种子
    parameter_seed = seed
    parameter_gen = ParameterGenerator(
        num_resources=params["num_resources"],
        num_items=params["num_items"],
        seed=parameter_seed,
        max_gamma=params["max_gamma"],
        resource_crowd=params["resource_crowd"],
        degree=params["degree"],
        T=params["T"],
        total_arrival=params["total_arrival"],
    )
    parameter_gen.update_parameter_range()

    generated_parameter, _ = parameter_gen.generate_parameter(set_ratio=ratio, enforce_max_gamma=enforce_max_gamma)

    # 2. 显式固定 sequence 的随机种子
    sequence_seed = (seed + 1_000_000) % (2**32)

    sequence = Sequence()
    sequence.generate_sequence(generated_parameter, _random=False, seed=sequence_seed)

    # 3. 为当前 instance 的各算法产生独立种子
    algorithm_names = [
        "greedy-bp",
        "lp",
        "/gamma-threshold",
        "large-small",
        "large-small-modified",
    ]

    seed_sequence = np.random.SeedSequence([algorithm_run_seed, iteration])
    child_sequences = seed_sequence.spawn(len(algorithm_names))

    algorithm_seeds = {
        algorithm: int(
            child_sequence.generate_state(
                1,
                dtype=np.uint32,
            )[0]
        )
        for algorithm, child_sequence in zip(
            algorithm_names,
            child_sequences,
        )
    }

    sim = Simulation(
        generated_parameter,
        sequence,
        calculate_upperbound=False,
        iteration=iteration,
    )

    sim.run_simulation(
        estimate=False,
        real_size_duration=False,
        algorithm_seeds=algorithm_seeds,
    )

    sim.calculate_measures()
    sim.save_simulation(file_name=csv_name)

    return sim.result



# def run_once(iteration, seed, params, csv_name, ratio=None, enforce_max_gamma=True):
#     if ratio is None:
#         ratio = RATIO
#     parameter_gen = ParameterGenerator(
#         num_resources=params["num_resources"],
#         num_items=params["num_items"],
#         seed=seed,
#         max_gamma=params["max_gamma"],
#         resource_crowd=params["resource_crowd"],
#         degree=params["degree"],
#         T=params["T"],
#         total_arrival=params["total_arrival"],
#     )
#     parameter_gen.update_parameter_range()

#     generated_parameter, _ = parameter_gen.generate_parameter(set_ratio=ratio,enforce_max_gamma=enforce_max_gamma)


#     sequence = Sequence()
#     sequence.generate_sequence(generated_parameter, True, seed)

#     sim = Simulation(generated_parameter, sequence, calculate_upperbound=False, iteration=iteration)
#     sim.run_simulation(estimate=False, real_size_duration=False)
#     sim.calculate_measures()
#     sim.save_simulation(file_name=csv_name)
#     return sim.result
def main():
    print(gp.gurobi.version())

    algorithm_run_seed = secrets.randbits(32)
    print(f"algorithm_run_seed={algorithm_run_seed}")

    global_iteration = 0

# def main():
#     print(gp.gurobi.version())

#     global_iteration = 0
    run_params = dict(FIXED_PARAMS)
    csv_name = "test.csv"

    # 统计容器：按算法聚合
    algo_stats = {}

    for run_idx in range(NUM_RUNS):
        seed = BASE_SEED + run_idx
        print(
            f"run={run_idx + 1}/{NUM_RUNS}, "
            f"seed={seed}, iteration={global_iteration}"
        )

        # 需要 run_once 返回 sim.result
        run_result = run_once(
            iteration=global_iteration,
            seed=seed,
            params=run_params,
            csv_name=csv_name,
            algorithm_run_seed=algorithm_run_seed
        )

        for algo, res in run_result.items():
            if algo not in algo_stats:
                algo_stats[algo] = {
                    "reward": 0.0,
                    "cr_denominator": 0.0,
                    "small": 0,
                    "medium": 0,
                    "large": 0,
                }


            optimal_reward = float(res["optimal_reward"])
            optimal_upperbound = float(res.get("optimal_upperbound", 0.0))
            cr_denominator = (
                min(optimal_reward, optimal_upperbound)
                if optimal_upperbound > 0
                else optimal_reward
            )

            algo_stats[algo]["reward"] += float(res["reward"])
            algo_stats[algo]["cr_denominator"] += cr_denominator
            algo_stats[algo]["small"] += int(res["accepted_items"][0])
            algo_stats[algo]["medium"] += int(res["accepted_items"][1])
            algo_stats[algo]["large"] += int(res["accepted_items"][2])

        global_iteration += 1

    print("\n=== FIXED_PARAMS 平均表现 ===")
    header = f"{'algo':<20} {'avg_CR':>8} {'small':>8} {'medium':>8} {'large':>8}"
    print(header)
    print("-" * len(header))
    for algo, s in algo_stats.items():
        avg_reward = s["reward"] / NUM_RUNS
        avg_denominator = s["cr_denominator"] / NUM_RUNS
        avg_cr = avg_reward / avg_denominator if avg_denominator > 0 else 0.0
        total = s["small"] + s["medium"] + s["large"]
        if total > 0:
            small_ratio = s["small"] / total
            medium_ratio = s["medium"] / total
            large_ratio = s["large"] / total
        else:
            small_ratio = medium_ratio = large_ratio = 0.0

        print(
            f"{algo:<20} "
            f"{avg_cr:>8.4f} "
            f"{small_ratio:>8.2%} "
            f"{medium_ratio:>8.2%} "
            f"{large_ratio:>8.2%}"
        )
    #
    # # 构造固定宏观参数实验的汇总 DataFrame
    # summary_rows = []

    # for algo, s in algo_stats.items():
    #     # 每次实验的平均收益和平均基准值
    #     avg_reward = s["reward"] / NUM_RUNS
    #     avg_denominator = s["cr_denominator"] / NUM_RUNS

    #     # 第一种平均 CR：
    #     # 总 reward / 总 denominator
    #     # 等价于 avg_reward / avg_denominator
    #     avg_cr = (
    #         s["reward"] / s["cr_denominator"]
    #         if s["cr_denominator"] > 0
    #         else 0.0
    #     )

    #     total_accepted = s["small"] + s["medium"] + s["large"]

    #     if total_accepted > 0:
    #         small_ratio = s["small"] / total_accepted
    #         medium_ratio = s["medium"] / total_accepted
    #         large_ratio = s["large"] / total_accepted
    #     else:
    #         small_ratio = 0.0
    #         medium_ratio = 0.0
    #         large_ratio = 0.0

    #     summary_rows.append({
    #         "algorithm": algo,
    #         "num_runs": NUM_RUNS,
    #         "total_reward": s["reward"],
    #         "total_cr_denominator": s["cr_denominator"],
    #         "avg_reward": avg_reward,
    #         "avg_cr_denominator": avg_denominator,
    #         "avg_CR": avg_cr,
    #         "small_ratio": small_ratio,
    #         "medium_ratio": medium_ratio,
    #         "large_ratio": large_ratio,
    #         "total_accepted": total_accepted,
    #     })

    # summary_df = pd.DataFrame(summary_rows)

    # # 保存 CSV
    # output_file = Path("result/fixed_params_summary.csv")
    # output_file.parent.mkdir(parents=True, exist_ok=True)
    # summary_df.to_csv(output_file, index=False)

    # print(f"Summary saved to {output_file}")


    for scan_param, scan_config in SCAN_DEFINITIONS.items():
        scan_values = build_scan_values(scan_config["start"], scan_config["stop"], scan_config["step"])
        csv_name = scan_config["csv"]
    
        print(f"\n=== Scan {scan_param} -> result/{csv_name} ===")
        for value in scan_values:
            run_params = dict(FIXED_PARAMS)
            run_params[scan_param] = value
    
            for run_idx in range(NUM_RUNS):
                seed = BASE_SEED + run_idx
                print(
                    f"{scan_param}={value}, run={run_idx + 1}/{NUM_RUNS}, "
                    f"seed={seed}, iteration={global_iteration}"
                )
                run_once(
                    iteration=global_iteration,
                    seed=seed,
                    params=run_params,
                    csv_name=csv_name,
                    algorithm_run_seed=algorithm_run_seed
                )
                global_iteration += 1




if __name__ == "__main__":
    main()
