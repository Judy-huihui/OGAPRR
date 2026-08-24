import time
import tqdm
import numpy as np
import math
from concurrent.futures import ProcessPoolExecutor, as_completed

from parameter import Parameter
from sequence import Sequence
from resource_allocator import Allocator


def _snapshot_parameter(parameter: Parameter):
    snapshot = {
        'num_resources': int(parameter.num_resources),
        'num_items': int(parameter.num_items),
        'capacities': parameter.capacities.tolist() if isinstance(parameter.capacities, np.ndarray) else parameter.capacities,
        'profits': parameter.profits.tolist() if isinstance(parameter.profits, np.ndarray) else parameter.profits,
        'sizes': parameter.sizes.tolist() if isinstance(parameter.sizes, np.ndarray) else parameter.sizes,
        'durations': parameter.durations.tolist() if isinstance(parameter.durations, np.ndarray) else parameter.durations,
        'arrivals': parameter.arrivals.tolist() if isinstance(parameter.arrivals, np.ndarray) else parameter.arrivals,
        'estimated_arrivals': parameter.estimated_arrivals.tolist() if isinstance(parameter.estimated_arrivals, np.ndarray) else parameter.estimated_arrivals,
        'total_arrivals': parameter.total_arrivals,
        'small_items': parameter.small_items,
        'medium_items': parameter.medium_items,
        'large_items': parameter.large_items,
        'T': int(parameter.T),
        'resource_large': parameter.resource_large,
        'resource_small': parameter.resource_small,
        'resource_large_modified': parameter.resource_large_modified,
        'resource_small_modified': parameter.resource_small_modified,
        'x': parameter.x.tolist() if isinstance(parameter.x, np.ndarray) else parameter.x,
        'GAP_RR_obj': parameter.GAP_RR_obj,
        'OPT_upperbound': parameter.OPT_upperbound,
        'gamma': parameter.gamma,
        'gamma_ls': parameter.gamma_ls,
        'gamma_ls_modified': parameter.gamma_ls_modified,
        'resource_crowd': parameter.resource_crowd,
        'resource_crowd_per_item': parameter.resource_crowd_per_item,
        'resource_crowd_limit': parameter.resource_crowd_limit,
        'theoretical_gamma': parameter.theoretical_gamma,
        'file': parameter.file,
        'ratio': parameter.ratio,
        'degree': parameter.degree,
        'lp_lower_bound': parameter.lp_lower_bound,
        'sample_gap': parameter.sample_gap,
    }
    return snapshot


def _restore_parameter(snapshot):
    parameter = Parameter()
    parameter.num_resources = int(snapshot['num_resources'])
    parameter.num_items = int(snapshot['num_items'])
    parameter.capacities = np.array(snapshot['capacities'])
    parameter.profits = np.array(snapshot['profits'])
    parameter.sizes = np.array(snapshot['sizes'])
    parameter.durations = np.array(snapshot['durations'])
    parameter.arrivals = np.array(snapshot['arrivals'])
    parameter.estimated_arrivals = np.array(snapshot['estimated_arrivals'])
    parameter.total_arrivals = snapshot['total_arrivals']
    parameter.small_items = snapshot['small_items']
    parameter.medium_items = snapshot['medium_items']
    parameter.large_items = snapshot['large_items']
    parameter.T = int(snapshot['T'])
    parameter.resource_large = snapshot['resource_large']
    parameter.resource_small = snapshot['resource_small']
    parameter.resource_large_modified = snapshot['resource_large_modified']
    parameter.resource_small_modified = snapshot['resource_small_modified']
    parameter.x = np.array(snapshot['x']) if snapshot['x'] is not None else None
    parameter.GAP_RR_obj = snapshot['GAP_RR_obj']
    parameter.OPT_upperbound = snapshot['OPT_upperbound']
    parameter.gamma = snapshot['gamma']
    parameter.gamma_ls = snapshot['gamma_ls']
    parameter.gamma_ls_modified = snapshot['gamma_ls_modified']
    parameter.resource_crowd = snapshot['resource_crowd']
    parameter.resource_crowd_per_item = snapshot['resource_crowd_per_item']
    parameter.resource_crowd_limit = snapshot['resource_crowd_limit']
    parameter.theoretical_gamma = snapshot['theoretical_gamma']
    parameter.file = snapshot['file']
    parameter.ratio = snapshot['ratio']
    parameter.degree = snapshot['degree']
    parameter.lp_lower_bound = snapshot['lp_lower_bound']
    parameter.sample_gap = snapshot['sample_gap']
    return parameter


def _run_one_iteration(payload):
    param_snapshot = payload['param_snapshot']
    iteration = payload['iteration']
    calculate_upperbound = payload['calculate_upperbound']
    estimate = payload['estimate']
    alpha = payload['alpha']
    seed = payload['seed']
    enable_timing = payload['enable_timing']

    timing_stats = {}

    def record_timing(stage, elapsed_seconds):
        if stage not in timing_stats:
            timing_stats[stage] = {'count': 0, 'total': 0.0, 'max': 0.0}
        stats = timing_stats[stage]
        stats['count'] += 1
        stats['total'] += elapsed_seconds
        stats['max'] = max(stats['max'], elapsed_seconds)

    iteration_start = time.perf_counter()
    parameter = _restore_parameter(param_snapshot)
    if enable_timing:
        parameter.set_timing(enable=True, timing_callback=record_timing)

    np.random.seed(seed)
    sequence_start = time.perf_counter()
    sequence = Sequence()
    sequence.generate_sequence(parameter, _random=True)
    record_timing('worker_sequence_generate', time.perf_counter() - sequence_start)

    sim_init_start = time.perf_counter()
    simulation = Simulation(parameter, sequence, calculate_upperbound=calculate_upperbound, iteration=iteration)
    simulation.alpha = alpha
    record_timing('worker_simulation_init', time.perf_counter() - sim_init_start)

    run_start = time.perf_counter()
    simulation.run_simulation(estimate=estimate)
    record_timing('worker_simulation_run', time.perf_counter() - run_start)

    measures_start = time.perf_counter()
    simulation.calculate_measures()
    record_timing('worker_simulation_calculate_measures', time.perf_counter() - measures_start)
    record_timing('worker_iteration_total', time.perf_counter() - iteration_start)

    return {
        'iteration': iteration,
        'result': simulation.result,
        'timing_stats': timing_stats,
    }

class Simulation:
    def __init__(self, parameter: Parameter, sequence: Sequence, calculate_upperbound=False, iteration=0):

        self.iteration = iteration
        self.parameter = parameter
        self.sequence = sequence
        self.alpha = 0.05
        self.max_T = int(max(sequence.arrival_time))

        # 采样实验的元数据；estimate=False 时保持默认值
        self.sample_horizon = 0.0
        self.sample_size = 0
        self.estimated_arrivals = np.asarray(parameter.estimated_arrivals, dtype=float).copy()

        self.greedy_allocator = Allocator(parameter)
        self.gamma_threshold_allocator = Allocator(parameter)
        self.large_small_allocator = Allocator(parameter)
        self.large_small_modified_allocator = Allocator(parameter)
        self.lp_allocator = Allocator(parameter)
        self.allocators = {
            'greedy-bp': self.greedy_allocator,
            '/gamma-threshold': self.gamma_threshold_allocator,
            'large-small': self.large_small_allocator,
            'large-small-modified': self.large_small_modified_allocator,
            'lp': self.lp_allocator
        }
        self.algorithms = ['greedy-bp', 'lp', '/gamma-threshold', 'large-small', 'large-small-modified']

        self.result = {}
        if calculate_upperbound:
            self.parameter.solve_OPT_model(self.sequence,time_limit=20)

        for algorithm in self.algorithms:
            self.result[algorithm] = {'reward': 0.0, 'optimal_reward': 0.0, 'optimal_upperbound':0.0,
                                      'resource_average_utilization': 0.0, 'accepted': 0.0,
                                  'resource_utilization': [0.0 for _ in range(self.parameter.num_resources)],
                                  'accepted_items': [0, 0, 0],
                                  'time_consumed': 0.0, 'CR': 0.0,
                                  }
            self.result[algorithm]['optimal_reward'] = round(self.parameter.GAP_RR_obj, 4)
            if self.parameter.OPT_upperbound is not None:
                self.result[algorithm]['optimal_upperbound'] = round(self.parameter.OPT_upperbound, 4)


    def run_simulation(self, estimate = False, real_size_duration = False,algorithm_seeds=None,):

        if estimate:
            original_T = float(self.parameter.T)
            self.sample_horizon = self.alpha * original_T
            allocation_T = int(round((1 - self.alpha) * original_T))

            if self.sample_horizon <= 0 or allocation_T <= 0:
                raise ValueError("alpha must satisfy 0 < alpha < 1")

            # 找到采样阶段 [0, alpha*T] 中的请求，并估计各类型到达率
            arrival_times = np.asarray(self.sequence.arrival_time, dtype=float)
            sample_end = int(
                np.searchsorted(arrival_times, self.sample_horizon, side='right')
            )
            sampled_items = np.asarray(
                self.sequence.arrival_item[:sample_end],
                dtype=int,
            )
            counts = np.bincount(
                sampled_items,
                minlength=self.parameter.num_items,
            ).astype(float)

            self.sample_size = sample_end
            self.estimated_arrivals = counts / self.sample_horizon

            # 采样算法的 LP 使用估计到达率和剩余规划期 T'=(1-alpha)T
            self.parameter.update_estimated_arrivals(
                estimated_arrivals=self.estimated_arrivals,
                planning_horizon=allocation_T,
            )

            # 只保留分配阶段的请求，并将时间轴平移到 [0, T']
            self.sequence.arrival_time = [
                round(t - self.sample_horizon, 2)
                for t in self.sequence.arrival_time[sample_end:]
            ]
            self.sequence.arrival_item = self.sequence.arrival_item[sample_end:]
            self.sequence.arrival_size = self.sequence.arrival_size[sample_end:]
            self.sequence.arrival_duration = self.sequence.arrival_duration[sample_end:]
            self.sequence.total_item = len(self.sequence.arrival_item)

            self.max_T = (
                int(max(self.sequence.arrival_time))
                if self.sequence.total_item > 0
                else 0
            )

            # Allocator 在初始化时缓存 T、x、gamma 和资源分类，因此必须重建
            self.allocators = {
                algorithm: Allocator(self.parameter)
                for algorithm in self.algorithms
            }

        for algorithm in self.algorithms:
            # 每个算法开始运行前，设置自己的随机种子
            if algorithm_seeds is not None:
                seed = algorithm_seeds.get(algorithm)
                if seed is not None:
                    np.random.seed(seed)

            allocator = self.allocators[algorithm]
            start_time = time.time()

            for i in range(self.sequence.total_item):
                item_type = self.sequence.arrival_item[i]
                arrival_time = self.sequence.arrival_time[i]
                item_size = self.sequence.arrival_size[i]
                item_duration = self.sequence.arrival_duration[i]

                if real_size_duration:
                    allocator.run(
                        algorithm,
                        self.parameter,
                        item_type,
                        arrival_time,
                        item_size=item_size,
                        item_duration=item_duration
                    )
                else:
                    allocator.run(
                        algorithm,
                        self.parameter,
                        item_type,
                        arrival_time
                    )

            end_time = time.time()
            self.result[algorithm]['time_consumed'] = np.round(end_time - start_time, 4)


    def calculate_measures(self):

        for algorithm in self.algorithms:

            allocator = self.allocators[algorithm]

            self.result[algorithm]['reward'] = round(allocator.reward, 4)
            if self.parameter.OPT_upperbound is not None:
                self.result[algorithm]['CR'] = round(self.result[algorithm]['reward'] / min(self.result[algorithm]['optimal_upperbound'],
                                                                                            self.result[algorithm]['optimal_reward']), 6)
            else:
                self.result[algorithm]['CR'] = round(self.result[algorithm]['reward'] / self.result[algorithm]['optimal_reward'], 6)

            self.result[algorithm]['accepted'] = round(1 - allocator.res_accepted.count(-1) / len(allocator.res_accepted), 4)

            for index in range(len(allocator.res_accepted)):
                if allocator.res_accepted[index] != -1:
                    if self.sequence.arrival_item[index] in self.parameter.small_items[allocator.res_accepted[index]]:
                        self.result[algorithm]['accepted_items'][0] += 1
                    elif self.sequence.arrival_item[index] in self.parameter.medium_items[allocator.res_accepted[index]]:
                        self.result[algorithm]['accepted_items'][1] += 1
                    else:
                        self.result[algorithm]['accepted_items'][2] += 1



            for i in range(self.parameter.num_resources):
                self.result[algorithm]['resource_utilization'][i] += sum([allocator.resource_level_all[t][i] for t in range(self.max_T + 1)])



            self.result[algorithm]['resource_average_utilization'] = round(1 - sum(self.result[algorithm]['resource_utilization']) / (self.max_T + 1) / sum(self.parameter.capacities), 4)

            for i in range(self.parameter.num_resources):
                self.result[algorithm]['resource_utilization'][i] = round(1 - self.result[algorithm]['resource_utilization'][i] / (self.max_T + 1) / self.parameter.capacities[i], 4)


    def save_simulation(self, file_path='result/', file_name='results_simulation.csv'):
        with open(file_path + file_name, 'a') as f:
            if f.tell() == 0:
                f.write(
                    "file,iteration,"
                    "max_gamma,resource_crowd,num_resources,num_items,degree,T,total_arrivals,ratio,"
                    "algorithm,optimal_reward,upperbound_reward,"
                    "avg_reward,avg_resource_utilization,avg_accepted_rate,avg_accepted_small,avg_accepted_medium,"
                    "avg_accepted_large,time,CR\n"
                )


            for algorithm in self.algorithms:
               f.write(
                f"{self.parameter.file},"
                f"{self.iteration},"
                f"{self.parameter.theoretical_gamma},"
                f"{self.parameter.resource_crowd},"
                f"{self.parameter.num_resources},"
                f"{self.parameter.num_items},"
                f"{self.parameter.degree},"
                f"{self.parameter.T},"
                f"{self.parameter.total_arrivals},"
                f"{self.parameter.ratio[0]},"
                f"{algorithm},"
                f"{self.result[algorithm]['optimal_reward']},"
                f"{self.result[algorithm]['optimal_upperbound']},"
                f"{self.result[algorithm]['reward']},"
                f"{self.result[algorithm]['resource_average_utilization']},"
                f"{self.result[algorithm]['accepted']},"
                f"{self.result[algorithm]['accepted_items'][0]},"
                f"{self.result[algorithm]['accepted_items'][1]},"
                f"{self.result[algorithm]['accepted_items'][2]},"
                f"{self.result[algorithm]['time_consumed']},"
                f"{self.result[algorithm]['CR']}\n"
                )


class Experiment:
    def __init__(self, parameter: Parameter, experiment_n=100, calculate_upperbound=False, enable_timing=False):
        self.parameter = parameter
        self.sequence = Sequence()
        self.experiment_n = experiment_n
        self.simulation = None
        self.result = {}
        self.calculate_upperbound = calculate_upperbound
        self.enable_timing = enable_timing
        self.timing_stats = {}
        self.parameter.set_timing(enable=enable_timing, timing_callback=self._record_timing)
        self.algorithms = ['greedy-bp', 'lp', '/gamma-threshold', 'large-small', 'large-small-modified']
        for algorithm in self.algorithms:
            self.result[algorithm] = {'reward': 0.0, 'optimal_reward': 0.0, 'optimal_upperbound':0.0,
                                      'resource_average_utilization': 0.0, 'accepted': 0.0,
                                      'resource_utilization': [0.0 for _ in range(self.parameter.num_resources)],
                                      'accepted_items': [0.0, 0.0, 0.0],
                                      'time_consumed': 0.0, 'CR': 0.0,
                                       }
            self.result[algorithm]['optimal_reward'] = round(self.parameter.GAP_RR_obj, 4)

    def _record_timing(self, stage, elapsed_seconds):
        if stage not in self.timing_stats:
            self.timing_stats[stage] = {
                'count': 0,
                'total': 0.0,
                'max': 0.0,
            }
        stats = self.timing_stats[stage]
        stats['count'] += 1
        stats['total'] += elapsed_seconds
        stats['max'] = max(stats['max'], elapsed_seconds)

    def print_timing_report(self):
        if not self.enable_timing:
            return
        print("\n=== TIMING REPORT ===")
        if not self.timing_stats:
            print("No timing stats collected.")
            return
        sorted_stats = sorted(self.timing_stats.items(), key=lambda x: x[1]['total'], reverse=True)
        for stage, stats in sorted_stats:
            avg_seconds = stats['total'] / stats['count'] if stats['count'] else 0.0
            print(
                f"[TIMING] {stage}: count={stats['count']} "
                f"total={stats['total']:.6f}s avg={avg_seconds:.6f}s max={stats['max']:.6f}s"
            )
        print("=== END TIMING REPORT ===\n")

    def _merge_timing_stats(self, external_stats):
        for stage, stats in external_stats.items():
            if stage not in self.timing_stats:
                self.timing_stats[stage] = {
                    'count': 0,
                    'total': 0.0,
                    'max': 0.0,
                }
            cur_stats = self.timing_stats[stage]
            cur_stats['count'] += stats['count']
            cur_stats['total'] += stats['total']
            cur_stats['max'] = max(cur_stats['max'], stats['max'])

    def save_simulation_result(self, simulation_result, iteration, file_path='result/', file_name='results_simulation.csv'):
        with open(file_path + file_name, 'a') as f:
            if f.tell() == 0:
                f.write(
                    "file,iteration,"
                    "max_gamma,resource_crowd,num_resources,num_items,degree,T,total_arrivals,ratio,"
                    "algorithm,optimal_reward,upperbound_reward,"
                    "avg_reward,avg_resource_utilization,avg_accepted_rate,avg_accepted_small,avg_accepted_medium,"
                    "avg_accepted_large,time,CR\n"
                )

            for algorithm in self.algorithms:
                f.write(
                    f"{self.parameter.file},"
                    f"{iteration},"
                    f"{self.parameter.theoretical_gamma},"
                    f"{self.parameter.resource_crowd},"
                    f"{self.parameter.num_resources},"
                    f"{self.parameter.num_items},"
                    f"{self.parameter.degree},"
                    f"{self.parameter.T},"
                    f"{self.parameter.total_arrivals},"
                    f"{self.parameter.ratio[0]},"
                    f"{algorithm},"
                    f"{simulation_result[algorithm]['optimal_reward']},"
                    f"{simulation_result[algorithm]['optimal_upperbound']},"
                    f"{simulation_result[algorithm]['reward']},"
                    f"{simulation_result[algorithm]['resource_average_utilization']},"
                    f"{simulation_result[algorithm]['accepted']},"
                    f"{simulation_result[algorithm]['accepted_items'][0]},"
                    f"{simulation_result[algorithm]['accepted_items'][1]},"
                    f"{simulation_result[algorithm]['accepted_items'][2]},"
                    f"{simulation_result[algorithm]['time_consumed']},"
                    f"{simulation_result[algorithm]['CR']}\n"
                )

    def run_experiments(self, file_path='result/', save_simulation = True, estimate = False, alpha = 0.05,
                        parallel=False, n_jobs=None, base_seed=3123108011):
        experiment_start = time.perf_counter()
        if parallel:
            snapshot_start = time.perf_counter()
            param_snapshot = _snapshot_parameter(self.parameter)
            self._record_timing('parallel_snapshot_parameter', time.perf_counter() - snapshot_start)
            payloads = [
                {
                    'param_snapshot': param_snapshot,
                    'iteration': i,
                    'calculate_upperbound': self.calculate_upperbound,
                    'estimate': estimate,
                    'alpha': alpha,
                    'seed': base_seed + i,
                    'enable_timing': self.enable_timing,
                }
                for i in range(self.experiment_n)
            ]

            submit_start = time.perf_counter()
            with ProcessPoolExecutor(max_workers=n_jobs) as executor:
                futures = [executor.submit(_run_one_iteration, payload) for payload in payloads]
                self._record_timing('parallel_submit', time.perf_counter() - submit_start)

                for future in tqdm.tqdm(as_completed(futures), total=self.experiment_n,
                                        desc='Experiment Loop', position=2, leave=False):
                    result_start = time.perf_counter()
                    worker_output = future.result()
                    self._record_timing('parallel_collect_result', time.perf_counter() - result_start)

                    if self.enable_timing:
                        self._merge_timing_stats(worker_output['timing_stats'])

                    if save_simulation:
                        save_start = time.perf_counter()
                        self.save_simulation_result(worker_output['result'], worker_output['iteration'], file_path=file_path)
                        self._record_timing('simulation_save', time.perf_counter() - save_start)

                    aggregation_start = time.perf_counter()
                    for algorithm in self.algorithms:
                        self.result[algorithm]['reward'] += worker_output['result'][algorithm]['reward']
                        self.result[algorithm]['optimal_upperbound'] += worker_output['result'][algorithm]['optimal_upperbound']
                        self.result[algorithm]['resource_average_utilization'] += worker_output['result'][algorithm]['resource_average_utilization']
                        self.result[algorithm]['accepted'] += worker_output['result'][algorithm]['accepted']
                        self.result[algorithm]['accepted_items'] = [
                            self.result[algorithm]['accepted_items'][idx] + worker_output['result'][algorithm]['accepted_items'][idx]
                            for idx in range(3)
                        ]
                        self.result[algorithm]['time_consumed'] += worker_output['result'][algorithm]['time_consumed']
                        self.result[algorithm]['resource_utilization'] = [
                            self.result[algorithm]['resource_utilization'][idx] + worker_output['result'][algorithm]['resource_utilization'][idx]
                            for idx in range(self.parameter.num_resources)
                        ]
                    self._record_timing('experiment_aggregate', time.perf_counter() - aggregation_start)
        else:
            for i in tqdm.trange(self.experiment_n, desc='Experiment Loop', position=2, leave=False):
                iteration_start = time.perf_counter()

                sequence_start = time.perf_counter()
                self.sequence.generate_sequence(self.parameter, _random=True)
                self._record_timing('sequence_generate', time.perf_counter() - sequence_start)

                simulation_init_start = time.perf_counter()
                self.simulation = Simulation(self.parameter, self.sequence, calculate_upperbound=self.calculate_upperbound, iteration=i)
                self._record_timing('simulation_init', time.perf_counter() - simulation_init_start)

                self.simulation.alpha = alpha

                run_simulation_start = time.perf_counter()
                self.simulation.run_simulation(estimate=estimate)
                self._record_timing('simulation_run', time.perf_counter() - run_simulation_start)

                measures_start = time.perf_counter()
                self.simulation.calculate_measures()
                self._record_timing('simulation_calculate_measures', time.perf_counter() - measures_start)

                if save_simulation:
                    save_simulation_start = time.perf_counter()
                    self.simulation.save_simulation(file_path=file_path)
                    self._record_timing('simulation_save', time.perf_counter() - save_simulation_start)

                aggregation_start = time.perf_counter()
                for algorithm in self.algorithms:
                    self.result[algorithm]['reward'] += self.simulation.result[algorithm]['reward']
                    self.result[algorithm]['optimal_upperbound'] += self.simulation.result[algorithm]['optimal_upperbound']
                    self.result[algorithm]['resource_average_utilization'] += self.simulation.result[algorithm]['resource_average_utilization']
                    self.result[algorithm]['accepted'] += self.simulation.result[algorithm]['accepted']
                    self.result[algorithm]['accepted_items'] = [self.result[algorithm]['accepted_items'][idx] + self.simulation.result[algorithm]['accepted_items'][idx] for idx in range(3)]
                    self.result[algorithm]['time_consumed'] += self.simulation.result[algorithm]['time_consumed']
                    self.result[algorithm]['resource_utilization'] = [self.result[algorithm]['resource_utilization'][idx] + self.simulation.result[algorithm]['resource_utilization'][idx] for idx in range(self.parameter.num_resources)]
                self._record_timing('experiment_aggregate', time.perf_counter() - aggregation_start)
                self._record_timing('experiment_iteration_total', time.perf_counter() - iteration_start)

        post_process_start = time.perf_counter()
        for algorithm in self.algorithms:
            self.result[algorithm]['reward'] = round(self.result[algorithm]['reward'] / self.experiment_n, 4)
            self.result[algorithm]['optimal_upperbound'] = round(self.result[algorithm]['optimal_upperbound'] / self.experiment_n, 4)
            self.result[algorithm]['resource_average_utilization'] = round(self.result[algorithm]['resource_average_utilization'] / self.experiment_n, 4)
            self.result[algorithm]['accepted'] = round(self.result[algorithm]['accepted'] / self.experiment_n, 4)
            self.result[algorithm]['accepted_items'] = [round(self.result[algorithm]['accepted_items'][i] / self.experiment_n, 4) for i in range(3)]
            self.result[algorithm]['time_consumed'] = round(self.result[algorithm]['time_consumed'] / self.experiment_n, 4)
            self.result[algorithm]['resource_utilization'] = [round(self.result[algorithm]['resource_utilization'][i] / self.experiment_n, 4) for i in range(self.parameter.num_resources)]
            if self.parameter.OPT_upperbound  is not None:
                self.result[algorithm]['CR'] = round(self.result[algorithm]['reward'] / min(self.result[algorithm]['optimal_upperbound'],
                                                                                            self.result[algorithm]['optimal_reward']), 4)
            else:
                self.result[algorithm]['CR'] = round(self.result[algorithm]['reward'] / self.result[algorithm]['optimal_reward'], 4)
        self._record_timing('experiment_post_process', time.perf_counter() - post_process_start)
        self._record_timing('experiment_total', time.perf_counter() - experiment_start)
        self.print_timing_report()

    def save_experiment(self, file_path='result/', file_name='results_experiment.csv', alpha=0):


        with open(file_path + file_name, 'a') as f:
            # 给输出的csv文件添加表头
            if f.tell() == 0:
                f.write(
                    "file,"
                    "max_gamma,resource_crowd,num_resources,num_items,degree,T,total_arrivals,ratio,alpha,"
                    "algorithm,optimal_reward, upperbound_reward,sample_gap,"
                    "avg_reward,avg_resource_utilization,avg_accepted_rate,avg_accepted_small,avg_accepted_medium,"
                    "avg_accepted_large,time,CR\n"
                )


            for algorithm in self.algorithms:
               f.write(
                f"{self.parameter.file},"
                f"{self.parameter.theoretical_gamma},"
                f"{self.parameter.resource_crowd},"
                f"{self.parameter.num_resources},"
                f"{self.parameter.num_items},"
                f"{self.parameter.degree},"
                f"{self.parameter.T},"
                f"{self.parameter.total_arrivals},"
                f"{self.parameter.ratio[0]},"
                f"{alpha},"
                f"{algorithm},"
                f"{self.result[algorithm]['optimal_reward']},"
                f"{self.result[algorithm]['optimal_upperbound']},"
                f"{self.parameter.sample_gap * (1 - alpha)},"
                f"{self.result[algorithm]['reward']},"
                f"{self.result[algorithm]['resource_average_utilization']},"
                f"{self.result[algorithm]['accepted']},"
                f"{self.result[algorithm]['accepted_items'][0]},"
                f"{self.result[algorithm]['accepted_items'][1]},"
                f"{self.result[algorithm]['accepted_items'][2]},"
                f"{self.result[algorithm]['time_consumed']},"
                f"{self.result[algorithm]['CR']}\n"
                )
