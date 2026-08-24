import copy
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd

from parameter import ParameterGenerator
from sequence import Sequence
from simulation import Simulation


# ============================================================
# Experiment configuration
# ============================================================

NUM_RUNS = 20
BASE_SEED = 3123108012

# Keep this fixed while scanning T.
ALPHA = 0.05

# Change these values to the T values required by the experiment.
T_VALUES = list(range(5000, 20001, 500))
# T_VALUES = list(range(500, 15001, 500))

RATIO = [1, 1, 1]
ENFORCE_MAX_GAMMA = True

FIXED_PARAMS = {
    "num_resources": 20,
    "num_items": 10,
    "max_gamma": 0.8,
    "resource_crowd": 1,
    "degree": 5,
    "total_arrival": 1,
}

# A fixed seed makes repeated executions reproducible.
ALGORITHM_RUN_SEED = 20260802

OUTPUT_DIR = Path("result")
RAW_OUTPUT_FILE = OUTPUT_DIR / "lambda_known_vs_unknown_raw.csv"
SUMMARY_OUTPUT_FILE = OUTPUT_DIR / "lambda_known_vs_unknown_summary.csv"

# The three requested algorithms.
# internal name -> paper/display name
ALGORITHM_LABELS = {
    "/gamma-threshold": "gamma-threshold",
    "large-small": "(L,MS)-reservation",
    "large-small-modified": "(LM,S)-reservation",
}
SELECTED_ALGORITHMS = list(ALGORITHM_LABELS)


# ============================================================
# Helpers
# ============================================================

def build_algorithm_seeds(t_value, run_idx):
    """Create one reproducible seed per algorithm.

    The same seed dictionary is used for the known and unknown conditions of
    the same (T, run), so the only intended condition change is whether the
    arrival rates are known and whether the sampling interval is discarded.
    """
    root = np.random.SeedSequence(
        [ALGORITHM_RUN_SEED, int(t_value), int(run_idx)]
    )
    children = root.spawn(len(SELECTED_ALGORITHMS))

    return {
        algorithm: int(
            child.generate_state(1, dtype=np.uint32)[0]
        )
        for algorithm, child in zip(SELECTED_ALGORITHMS, children)
    }


def restrict_to_selected_algorithms(simulation):
    """Remove lp and greedy from this simulation."""
    simulation.algorithms = SELECTED_ALGORITHMS.copy()
    simulation.allocators = {
        algorithm: simulation.allocators[algorithm]
        for algorithm in SELECTED_ALGORITHMS
    }
    simulation.result = {
        algorithm: simulation.result[algorithm]
        for algorithm in SELECTED_ALGORITHMS
    }


def run_condition(
    base_parameter,
    sequence,
    condition,
    alpha,
    algorithm_seeds,
    iteration,
):
    """Run known and unknown arrival-rate settings through Simulation."""
    if condition not in {"known", "unknown"}:
        raise ValueError(f"Unsupported condition: {condition}")

    # 两种条件使用相同 instance、sequence 和算法随机种子，但对象彼此独立
    parameter = copy.deepcopy(base_parameter)
    sequence_copy = copy.deepcopy(sequence)

    simulation = Simulation(
        parameter,
        sequence_copy,
        calculate_upperbound=False,
        iteration=iteration,
    )
    restrict_to_selected_algorithms(simulation)

    simulation.alpha = alpha
    simulation.run_simulation(
        estimate=(condition == "unknown"),
        algorithm_seeds=algorithm_seeds,
    )
    simulation.calculate_measures()

    estimated_rates = np.asarray(
        simulation.estimated_arrivals,
        dtype=float,
    )
    true_rates = np.asarray(base_parameter.arrivals, dtype=float)

    metadata = {
        "sample_horizon": simulation.sample_horizon,
        "sample_size": simulation.sample_size,
        "estimated_total_arrival": float(np.sum(estimated_rates)),
        "arrival_l1_error": (
            float(np.sum(np.abs(estimated_rates - true_rates)))
            if condition == "unknown"
            else 0.0
        ),
        "arrival_l2_error": (
            float(np.sqrt(np.sum((estimated_rates - true_rates) ** 2)))
            if condition == "unknown"
            else 0.0
        ),
    }

    return simulation.result, metadata

def result_rows(
    result,
    metadata,
    condition,
    t_value,
    run_idx,
    instance_seed,
    iteration,
):
    rows = []

    condition_label = {
        "known": "known-arrival-rate",
        "unknown": "estimated-arrival-rate",
    }[condition]

    for algorithm in SELECTED_ALGORITHMS:
        algorithm_result = result[algorithm]

        rows.append(
            {
                "T": int(t_value),
                "alpha": float(ALPHA),
                "run": int(run_idx),
                "iteration": int(iteration),
                "instance_seed": int(instance_seed),
                "condition": condition_label,
                "algorithm": algorithm,
                # "algorithm_name": ALGORITHM_LABELS[algorithm],
                "sample_horizon": metadata["sample_horizon"],
                "sample_size": metadata["sample_size"],
                "estimated_total_arrival": metadata[
                    "estimated_total_arrival"
                ],
                "arrival_l1_error": metadata["arrival_l1_error"],
                "arrival_l2_error": metadata["arrival_l2_error"],
                "optimal_reward": float(
                    algorithm_result["optimal_reward"]
                ),
                "reward": float(algorithm_result["reward"]),
                "CR": float(algorithm_result["CR"]),
                "accepted_rate": float(
                    algorithm_result["accepted"]
                ),
                "accepted_small": int(
                    algorithm_result["accepted_items"][0]
                ),
                "accepted_medium": int(
                    algorithm_result["accepted_items"][1]
                ),
                "accepted_large": int(
                    algorithm_result["accepted_items"][2]
                ),
                "resource_average_utilization": float(
                    algorithm_result[
                        "resource_average_utilization"
                    ]
                ),
                "time_consumed": float(
                    algorithm_result["time_consumed"]
                ),
            }
        )

    return rows


def build_summary(raw_df):
    group_columns = [
        "T",
        "alpha",
        "condition",
        "algorithm",
        # "algorithm_name",
    ]

    summary = (
        raw_df.groupby(group_columns, as_index=False)
        .agg(
            num_runs=("run", "count"),
            avg_optimal_reward=("optimal_reward", "mean"),
            avg_reward=("reward", "mean"),
            avg_accepted_rate=("accepted_rate", "mean"),
            avg_accepted_small=("accepted_small", "mean"),
            avg_accepted_medium=("accepted_medium", "mean"),
            avg_accepted_large=("accepted_large", "mean"),
            avg_resource_utilization=("resource_average_utilization", "mean"),
            avg_time_consumed=("time_consumed", "mean"),
            avg_sample_size=("sample_size", "mean"),
            avg_estimated_total_arrival=("estimated_total_arrival", "mean"),
            avg_arrival_l1_error=("arrival_l1_error", "mean"),
            avg_arrival_l2_error=("arrival_l2_error", "mean"),
        )
    )
    summary["avg_CR"] = summary["avg_reward"] / summary["avg_optimal_reward"]

    condition_order = {
        "known-arrival-rate": 0,
        "estimated-arrival-rate": 1,
    }
    algorithm_order = {
        "/gamma-threshold": 0,
        "large-small": 1,
        "large-small-modified": 2,
    }

    summary["_condition_order"] = summary["condition"].map(
        condition_order
    )
    summary["_algorithm_order"] = summary["algorithm"].map(
        algorithm_order
    )

    summary = (
        summary.sort_values(
            ["T", "_condition_order", "_algorithm_order"]
        )
        .drop(columns=["_condition_order", "_algorithm_order"])
        .reset_index(drop=True)
    )

    return summary


# ============================================================
# Main experiment
# ============================================================

def main():
    print(f"Gurobi version: {gp.gurobi.version()}")
    print(f"alpha={ALPHA}")
    print(f"T values={T_VALUES}")
    print(f"selected algorithms={SELECTED_ALGORITHMS}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    global_iteration = 0

    for t_value in T_VALUES:
        for run_idx in range(NUM_RUNS):
            instance_seed = BASE_SEED + run_idx

            params = dict(FIXED_PARAMS)
            params["T"] = int(t_value)

            print(
                f"T={t_value}, "
                f"run={run_idx + 1}/{NUM_RUNS}, "
                f"seed={instance_seed}, "
                f"iteration={global_iteration}"
            )

            parameter_generator = ParameterGenerator(
                num_resources=params["num_resources"],
                num_items=params["num_items"],
                seed=instance_seed,
                max_gamma=params["max_gamma"],
                resource_crowd=params["resource_crowd"],
                degree=params["degree"],
                T=params["T"],
                total_arrival=params["total_arrival"],
            )
            parameter_generator.update_parameter_range()

            base_parameter, _ = parameter_generator.generate_parameter(
                set_ratio=RATIO,
                enforce_max_gamma=ENFORCE_MAX_GAMMA,
            )

            # The known and unknown conditions share exactly this sequence.
            sequence_seed = (instance_seed + 1_000_000) % (2**32)
            sequence = Sequence()
            sequence.generate_sequence(
                base_parameter,
                _random=False,
                seed=sequence_seed,
            )

            algorithm_seeds = build_algorithm_seeds(
                t_value=t_value,
                run_idx=run_idx,
            )

            for condition in ("known", "unknown"):
                condition_result, metadata = run_condition(
                    base_parameter=base_parameter,
                    sequence=sequence,
                    condition=condition,
                    alpha=ALPHA,
                    algorithm_seeds=algorithm_seeds,
                    iteration=global_iteration,
                )

                all_rows.extend(
                    result_rows(
                        result=condition_result,
                        metadata=metadata,
                        condition=condition,
                        t_value=t_value,
                        run_idx=run_idx,
                        instance_seed=instance_seed,
                        iteration=global_iteration,
                    )
                )

            global_iteration += 1

    raw_df = pd.DataFrame(all_rows)
    raw_df.to_csv(RAW_OUTPUT_FILE, index=False)

    summary_df = build_summary(raw_df)
    summary_df.to_csv(SUMMARY_OUTPUT_FILE, index=False)

    print("\n=== Six original configurations for each T ===")
    print(
        summary_df[
            [
                "T",
                "condition",
                # "algorithm_name",
                "avg_reward",
                # "std_reward",
                "avg_CR",
                # "std_CR",
                "avg_accepted_rate",
            ]
        ].to_string(index=False)
    )

    print(f"\nRaw results saved to: {RAW_OUTPUT_FILE}")
    print(f"Summary saved to: {SUMMARY_OUTPUT_FILE}")


if __name__ == "__main__":
    main()
 