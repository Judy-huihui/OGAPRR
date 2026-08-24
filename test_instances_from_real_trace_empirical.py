import math
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import trange

from sequence import Sequence
from simulation import Simulation
from real_trace_loader import build_parameter_from_trace


# ============================================================
# Experiment configuration
# ============================================================
CSV_PATH = "aggregated_jobs.csv"

NUM_RESOURCES = 8
CAPACITY_CPU = 64
DEGREE = 1
USE_MEMORY_AS_SIZE = False

RHO_TARGET = 1.0

# Number of independently generated arrival sequences.
# Offline OPT is solved once for every sequence, so this can be expensive.
NUM_SEQUENCES = 30

# Distinct seeds are used for sequence generation and algorithm randomization.
BASE_SEQUENCE_SEED = 2026080700
BASE_ALGORITHM_SEED = 2026085700

# Time limit for solving the offline problem for each realized sequence.
# The interpretation of the returned value depends on solve_OPT_model():
# it must be an exact offline optimum to call the final ratio E[ALG]/E[OPT].
OPT_TIME_LIMIT = 25

DETAIL_OUTPUT_FILE = "instances_from_real_trace_empirical_detail.csv"
SUMMARY_OUTPUT_FILE = "instances_from_real_trace_empirical_summary.csv"

ALGORITHMS = [
    "greedy-bp",
    "lp",
    "/gamma-threshold",
    "large-small",
    "large-small-modified",
]


def print_instance_information(parameter, rho_raw, rho_new, alpha):
    print("\n===== Instance information =====")
    print(f"raw crowdedness rho = {rho_raw:.6f}")
    print(f"target crowdedness rho = {RHO_TARGET:.6f}")
    print(f"arrival-rate scaling factor = {alpha:.6f}")
    print(f"scaled crowdedness rho = {rho_new:.6f}")
    print(f"T = {parameter.T}")
    print(f"total arrival rate = {np.sum(parameter.arrivals):.6f}")
    # GAP_RR_obj 是松弛后的线性规划的最优值
    print(f"GAP-RR objective = {parameter.GAP_RR_obj:.6f}")

    print("\n===== Item classification =====")
    print("capacities =", parameter.capacities)
    for resource in range(parameter.num_resources):
        print(
            f"resource={resource}, "
            f"small={parameter.small_items[resource]}, "
            f"medium={parameter.medium_items[resource]}, "
            f"large={parameter.large_items[resource]}"
        )

    print("\n===== Resource partition =====")
    print("resource_large =", parameter.resource_large)
    print("resource_small =", parameter.resource_small)
    print(
        "resource_large_modified =",
        parameter.resource_large_modified,
    )
    print(
        "resource_small_modified =",
        parameter.resource_small_modified,
    )


def generate_sequence(parameter, seed):
    """
    Generate one independent Poisson-arrival sequence.

    sequence.generate_sequence() in the current project accepts a seed
    argument, so explicitly passing a different seed is essential.
    """
    sequence = Sequence()
    sequence.generate_sequence(
        parameter,
        _random=False,
        seed=seed,
    )

    if sequence.total_item == 0:
        raise RuntimeError(
            f"The generated sequence is empty (seed={seed})."
        )

    return sequence


def solve_realized_offline_opt(parameter, sequence):
    """
    Solve the offline problem for the current realized sequence.

    Important:
    - This value must correspond to the same realized sequence used by
      all five online algorithms.
    - Do not use GAP_RR_obj as the realized offline OPT.
    """
    # solve_OPT_model()函数返回的是离线OPT的目标函数的上界
    parameter.OPT_upperbound = None
    parameter.solve_OPT_model(
        sequence,
        time_limit=OPT_TIME_LIMIT,
        _print=False,
    )

    if parameter.OPT_upperbound is None:
        raise RuntimeError(
            "solve_OPT_model() did not return an offline objective value."
        )

    offline_opt = float(parameter.OPT_upperbound)

    if not np.isfinite(offline_opt) or offline_opt <= 0:
        raise RuntimeError(
            f"Invalid offline objective value: {offline_opt}"
        )

    return offline_opt


def run_one_sequence(parameter, iteration):
    sequence_seed = BASE_SEQUENCE_SEED + iteration
    algorithm_seeds = {
        algorithm: (
            BASE_ALGORITHM_SEED
            + iteration * len(ALGORITHMS)
            + algorithm_index
        )
        for algorithm_index, algorithm in enumerate(ALGORITHMS)
    }

    sequence = generate_sequence(
        parameter,
        seed=sequence_seed,
    )

    # Keep parameter.T fixed. Do not replace it with the last arrival time,
    # because the LP and arrival rates were constructed for this horizon.
    offline_opt = solve_realized_offline_opt(
        parameter,
        sequence,
    )
    # offline_opt = float(parameter.GAP_RR_obj)


    simulation = Simulation(
        parameter,
        sequence,
        calculate_upperbound=False,
        iteration=iteration,
    )
    simulation.run_simulation(
        estimate=False,
        real_size_duration=True,
        algorithm_seeds=algorithm_seeds,
    )
    simulation.calculate_measures()

    rows = []

    for algorithm in ALGORITHMS:
        result = simulation.result[algorithm]
        reward = float(result["reward"])

        # Per-sequence ratio is useful diagnostically, but the final
        # empirical competitive ratio is NOT the average of these values.
        sequence_ratio = reward / offline_opt

        rows.append(
            {
                "iteration": iteration,
                "sequence_seed": sequence_seed,
                "algorithm_seed": algorithm_seeds[algorithm],
                "algorithm": algorithm,
                "sequence_total_items": int(sequence.total_item),
                "algorithm_reward": reward,
                "offline_opt": offline_opt,
                "offline_status": parameter.OPT_status,
                "offline_incumbent": parameter.OPT_incumbent,
                "offline_mip_gap": parameter.OPT_mip_gap,
                "sequence_ratio": sequence_ratio,
                "accepted_rate": float(result["accepted"]),
                "accepted_small": float(result["accepted_items"][0]),
                "accepted_medium": float(result["accepted_items"][1]),
                "accepted_large": float(result["accepted_items"][2]),
                "resource_average_utilization": float(
                    result["resource_average_utilization"]
                ),
                "time_consumed": float(result["time_consumed"]),
            }
        )

    return rows


def build_summary(detail_df):
    summary_rows = []

    # offline_opt is repeated once for every algorithm in the detail table.
    # Use one row per sequence when computing E[OPT].
    opt_by_sequence = (
        detail_df[
            ["iteration", "offline_opt"]
        ]
        .drop_duplicates(subset=["iteration"])
        .sort_values("iteration")
    )

    mean_opt = float(opt_by_sequence["offline_opt"].mean())
    std_opt = float(opt_by_sequence["offline_opt"].std(ddof=1))

    for algorithm in ALGORITHMS:
        algorithm_df = detail_df[
            detail_df["algorithm"] == algorithm
        ].copy()

        mean_reward = float(
            algorithm_df["algorithm_reward"].mean()
        )

        # Required empirical competitive ratio:
        #     E[ALG] / E[OPT]
        empirical_cr = mean_reward / mean_opt

        summary_rows.append(
            {
                "algorithm": algorithm,
                "num_sequences": len(algorithm_df),
                "mean_algorithm_reward": mean_reward,
                "std_algorithm_reward": float(
                    algorithm_df["algorithm_reward"].std(ddof=1)
                ),
                "mean_offline_opt": mean_opt,
                "std_offline_opt": std_opt,
                "empirical_competitive_ratio": empirical_cr,
                # This is reported only as a diagnostic. In general:
                # mean(ALG/OPT) != E[ALG]/E[OPT].
                "mean_per_sequence_ratio": float(
                    algorithm_df["sequence_ratio"].mean()
                ),
                "std_per_sequence_ratio": float(
                    algorithm_df["sequence_ratio"].std(ddof=1)
                ),
                "mean_accepted_rate": float(
                    algorithm_df["accepted_rate"].mean()
                ),
                "mean_accepted_small": float(
                    algorithm_df["accepted_small"].mean()
                ),
                "mean_accepted_medium": float(
                    algorithm_df["accepted_medium"].mean()
                ),
                "mean_accepted_large": float(
                    algorithm_df["accepted_large"].mean()
                ),
                "mean_resource_utilization": float(
                    algorithm_df[
                        "resource_average_utilization"
                    ].mean()
                ),
                "mean_time_consumed": float(
                    algorithm_df["time_consumed"].mean()
                ),
            }
        )

    return pd.DataFrame(summary_rows)


def main():
    parameter, _ = build_parameter_from_trace(
        csv_path=CSV_PATH,
        num_resources=NUM_RESOURCES,
        capacity_cpu=CAPACITY_CPU,
        degree=DEGREE,
        use_memory_as_size=USE_MEMORY_AS_SIZE,
    )

    # Calculate the crowdedness of the original trace-derived parameters.
    numerator_raw = np.sum(
        parameter.sizes
        * parameter.durations
        * parameter.arrivals
    )
    denominator = np.sum(parameter.capacities)
    rho_raw = numerator_raw / denominator

    # Scale all type arrival rates proportionally to reach RHO_TARGET.
    alpha = RHO_TARGET / rho_raw
    scaled_arrivals = parameter.arrivals * alpha

    parameter.arrivals = scaled_arrivals.copy()
    parameter.estimated_arrivals = scaled_arrivals.copy()
    parameter.total_arrivals = float(
        np.sum(scaled_arrivals)
    )

    # Re-solve the LP and rebuild all classifications/partitions after
    # changing arrival rates.
    parameter.update()

    numerator_new = np.sum(
        parameter.sizes
        * parameter.durations
        * parameter.arrivals
    )
    rho_new = numerator_new / denominator

    print_instance_information(
        parameter,
        rho_raw=rho_raw,
        rho_new=rho_new,
        alpha=alpha,
    )

    all_rows = []

    for iteration in trange(
        NUM_SEQUENCES,
        desc="Empirical CR experiment",
    ):
        rows = run_one_sequence(
            parameter,
            iteration=iteration,
        )
        all_rows.extend(rows)

        # Print a compact progress line every five sequences.
        if (
            (iteration + 1) % 5 == 0
            or iteration == NUM_SEQUENCES - 1
        ):
            print(
                f"\ncompleted {iteration + 1}/{NUM_SEQUENCES} sequences"
            )

    detail_df = pd.DataFrame(all_rows)
    summary_df = build_summary(detail_df)

    detail_df.to_csv(
        DETAIL_OUTPUT_FILE,
        index=False,
    )
    summary_df.to_csv(
        SUMMARY_OUTPUT_FILE,
        index=False,
    )

    print("\n===== Empirical competitive ratios =====")
    print(
        summary_df[
            [
                "algorithm",
                "mean_algorithm_reward",
                "mean_offline_opt",
                "empirical_competitive_ratio",
                "mean_per_sequence_ratio",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nDefinition used:")
    print(
        "empirical competitive ratio "
        "= mean(ALG reward) / mean(realized offline OPT)"
    )
    print(
        "The column mean_per_sequence_ratio is only diagnostic "
        "and is not used as the empirical CR."
    )

    print(f"\nDetail output: {DETAIL_OUTPUT_FILE}")
    print(f"Summary output: {SUMMARY_OUTPUT_FILE}")


if __name__ == "__main__":
    main()
