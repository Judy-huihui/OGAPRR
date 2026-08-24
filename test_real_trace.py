import numpy as np
from sequence import Sequence
from simulation import Simulation
from real_trace_loader import build_parameter_from_trace


if __name__ == "__main__":
    csv_path = "aggregated_jobs.csv"

    parameter, cluster_to_idx = build_parameter_from_trace(
        csv_path=csv_path,
        num_resources=8,
        capacity_cpu=64,
        degree=1,
        use_memory_as_size=False,   # 先用 cpu 做 size
    )

    # 输出每种在线到达类型的到达率
    print("\nParameter arrivals (arrival rates per item type):")
    for idx, rate in enumerate(parameter.arrivals):
        print(f"  type={idx}, arrival_rate={rate}")
    print(f"  total_arrivals={parameter.total_arrivals}\n")

    parameter.update()

    print("\n=== Item classification ===")
    print("capacities =", parameter.capacities)
    
    for r in range(parameter.num_resources):
        print(
            f"resource={r}, "
            f"small={parameter.small_items[r]}, "
            f"medium={parameter.medium_items[r]}, "
            f"large={parameter.large_items[r]}"
        )
    
    print("\n=== Resource partition ===")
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

    sequence = Sequence()

    # sequence.generate_sequence(parameter,_random=True)
    sequence.generate_sequence_from_trace(csv_path, cluster_to_idx=cluster_to_idx)

    type_info = {}
    for item_type, size, duration in zip(
        sequence.arrival_item,
        sequence.arrival_size,
        sequence.arrival_duration,
    ):
        if item_type not in type_info:
            type_info[item_type] = {
                "size": size,
                "duration": duration,
                "count": 0,
            }
        type_info[item_type]["count"] += 1

    # 输出每种在线到达类型的 size 和 duration
    print("\nGenerated sequence item types and size/duration:")
    for item_type in sorted(type_info):
        info = type_info[item_type]
        print(
            f"  type={item_type}, size={info['size']}, duration={info['duration']}, count={info['count']}"
        )


    # 计算并输出当前数据的资源拥挤度
    print("\n===== Crowdedness Ratio ρ =====")
    numerator = np.sum(parameter.sizes * parameter.durations * parameter.arrivals)
    denominator = np.sum(parameter.capacities)
    rho = numerator / denominator
    print(f"ρ = {numerator:.4f} / {denominator:.4f} = {rho:.4f}")

    sim = Simulation(parameter, sequence, calculate_upperbound=False, iteration=0)
    sim.run_simulation(estimate=False,real_size_duration=True)
    sim.calculate_measures()
    sim.save_simulation(file_name='real_trace.csv')


    print("\n=== Real Trace Replay Result ===")
    for algo, res in sim.result.items():
        print(
            algo,
            "reward=", res["reward"],
            "accepted=", res["accepted"],
            "CR=", res["CR"]
        )
