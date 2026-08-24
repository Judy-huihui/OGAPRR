import json
import math
import time
import os
import numpy as np


class Parameter:
    def __init__(self,):
        self.num_resources = None
        self.num_items = None
        self.capacities = None
        self.profits = None
        self.sizes = None
        self.durations = None
        self.arrivals = None
        self.estimated_arrivals = None
        self.total_arrivals = None
        self.small_items = None
        self.medium_items = None
        self.large_items = None
        self.T = 50000
        self.resource_large = []
        self.resource_small = []
        self.resource_large_modified = []
        self.resource_small_modified = []
        self.x = None
        self.GAP_RR_obj = None
        self.OPT_upperbound = None
        self.OPT_incumbent = None
        self.OPT_mip_gap = None
        self.OPT_status = None

        self.gamma = None
        self.gamma_ls = None
        self.gamma_ls_modified = None

        # 关于数据集的参数
        self.resource_crowd = None
        self.resource_crowd_per_item = None
        self.resource_crowd_limit = None
        self.theoretical_gamma = None
        self.file = None
        self.ratio = None
        self.degree = None
        self.lp_lower_bound = None

        self.sample_gap = None
        self.enable_timing = False
        self.timing_callback = None

    def set_timing(self, enable=False, timing_callback=None):
        self.enable_timing = enable
        self.timing_callback = timing_callback

    def _record_timing(self, stage, elapsed_seconds):
        if self.enable_timing and self.timing_callback is not None:
            self.timing_callback(stage, elapsed_seconds)


    # 从外界输入参数
    def set_parameters(self, capacities=None, profits=None, sizes=None, durations=None, arrivals=None, degree = None):
        if capacities is not None:
            self.capacities = capacities
            self.num_resources = len(capacities)
        if profits is not None:
            self.profits = profits
        if sizes is not None:
            self.sizes = sizes
            self.num_items = len(sizes)
        if durations is not None:
            self.durations = durations
        if arrivals is not None:
            self.arrivals = arrivals
            self.estimated_arrivals = arrivals.copy()
            self.total_arrivals = np.round(sum(self.arrivals), 2)
        if degree is not None:
            self.degree = degree
        self.update()

    # 从json文件中读取参数
    def read_parameters(self, folder_path, file_name):
        file_path = os.path.join(folder_path, file_name)
        with open(file_path, 'r') as f:
            params = json.load(f)
        self.capacities = np.array(params["capacities"])
        self.num_resources = np.array(len(params["capacities"]))
        self.profits = np.array(params["profits"])
        self.sizes = np.array(params["sizes"])
        self.num_items = len(params["sizes"])
        self.durations = np.array(params["durations"])
        self.arrivals = np.array(params["arrival_rates"])
        self.estimated_arrivals = np.array(params["arrival_rates"])
        self.total_arrivals = np.round(sum(self.arrivals), 2)
        self.degree = params["degree"]
        self.ratio = params["ratio"]
        self.classify_items()
        self.T = params["T"]
        self.file = file_name
        self.update()

    # 依据物品大小划分物品
    def classify_items(self):
        small_items = []
        medium_items = []
        large_items = []
        for i in range(self.num_resources):
            large_item = []
            medium_item = []
            small_item = []
            for j in range(self.num_items):
                if self.sizes[j] < self.capacities[i] * 1 / 3.0:
                    small_item.append(j)
                elif self.sizes[j] < self.capacities[i] * 0.5:
                    medium_item.append(j)
                else:
                    large_item.append(j)
            small_items.append(small_item)
            medium_items.append(medium_item)
            large_items.append(large_item)
        self.small_items = small_items
        self.medium_items = medium_items
        self.large_items = large_items

    # 计算大、中、小物品的对利润的贡献，决定资源的归属
    def classify_resource(self, modified = False):
        _resource_large = []
        _resource_small = []
        for i in range(self.num_resources):
            large_profit, medium_profit, small_profit = 0, 0, 0
            for j in self.large_items[i]:
                large_profit += self.profits[i][j] * self.x[i, j]
            for j in self.medium_items[i]:
                medium_profit += self.profits[i][j] * self.x[i, j]
            for j in self.small_items[i]:
                small_profit += self.profits[i][j] * self.x[i, j]

            if not modified:
                # 大物品的利润贡献大于中、小物品的总和，资源i归属于大物品
                if large_profit > (medium_profit + small_profit) * 0.567 / 0.333:    # 0.567 0.333 是为啥？
                    _resource_large.append(i)
                else:
                    _resource_small.append(i)

            else:
                # 小物品的利润贡献大于大、中物品的总和，资源i归属于小物品
                if small_profit > (medium_profit + large_profit) * 0.4 / 0.426:     # 0.4 0.426 是为啥？
                    _resource_small.append(i)
                else:
                    _resource_large.append(i)
        return _resource_large, _resource_small

    def solve_GAPRR_model(self, _print = False):
        from solver import Solver
        LP_solver = Solver(self, timing_callback=self.timing_callback if self.enable_timing else None)
        LP_solver.load_GAPRR_model()
        solve_start = time.perf_counter()
        self.x, self.GAP_RR_obj = LP_solver.solve_GAPRR(_print=_print)
        self._record_timing('parameter_solve_gaprr_model', time.perf_counter() - solve_start)

    def solve_OPT_model(self, arrival_seq, time_limit=25, _print = False):
        from solver import Solver
        LP_solver = Solver(self, timing_callback=self.timing_callback if self.enable_timing else None)
        LP_solver.load_OPT_model(arrival_seq)
        solve_start = time.perf_counter()
        result = LP_solver.solve_OPT(_print=_print, time_limit=time_limit)
        self.OPT_upperbound = result["upper_bound"]
        self.OPT_incumbent = result["incumbent"]
        self.OPT_mip_gap = result["mip_gap"]
        self.OPT_status = result["status"]
        self._record_timing('parameter_solve_opt_model', time.perf_counter() - solve_start)

    def calculate_gammas(self):   #这几个gamma分别是啥，为啥这样算？
        gamma_theoretical = []
        gamma = []
        gamma_ls = []
        gamma_ls_modified = []
        for i in range(self.num_resources):
            max_assigned_theoretical = max([self.sizes[j] for j in range(self.num_items) if self.profits[i][j] > 0], default=0)
            max_assigned = max([self.sizes[j] for j in range(self.num_items) if self.x[i, j] > 0], default=0)
            max_assigned_ls = max([self.sizes[j] for j in range(self.num_items) if self.x[i, j] > 0 and j not in self.large_items[i]], default=0)
            max_assigned_ls_modified = max([self.sizes[j] for j in self.small_items[i] if self.x[i, j] > 0], default=0)
            gamma.append(max_assigned / self.capacities[i])
            gamma_ls.append(max_assigned_ls / self.capacities[i])
            gamma_ls_modified.append(max_assigned_ls_modified / self.capacities[i])
            gamma_theoretical.append(max_assigned_theoretical / self.capacities[i])
        self.gamma = gamma
        self.gamma_ls = gamma_ls
        self.gamma_ls_modified = gamma_ls_modified
        self.theoretical_gamma = round(max(gamma_theoretical),4)
        return gamma

    def calculate_resource_crowd(self):
        resource_crowd = np.sum([self.sizes[j] * self.durations[j] * self.arrivals[j] for j in range(self.num_items)]) / np.sum(self.capacities)
        resource_crowd_per_item = []
        resource_crowd_limit = []
        for j in range(self.num_items):
            resource_crowd_per_item.append(round(self.sizes[j] * self.durations[j] * self.arrivals[j] / np.sum(self.capacities), 2))
            resource_crowd_limit.append(round(self.sizes[j] * self.durations[j] / np.sum(self.capacities), 2))
        self.resource_crowd = round(resource_crowd, 2)
        self.resource_crowd_per_item = resource_crowd_per_item
        self.resource_crowd_limit = resource_crowd_limit

    def calculate_lp_lower_bound(self):
        deltas = [0 for _ in range(self.num_resources)]

        # for _ in range(self.num_resources):
        #     deltas[_] = self.capacities[_] / np.sum([self.sizes[j] * self.arrivals[j] * self.durations[j] for j in range(self.num_items) if self.profits[_][j] > 0])

        self.lp_lower_bound = min(deltas)

    def calculate_sample_gap(self):
        self.sample_gap = (1 - 2 * math.sqrt(4 * math.log(20) / (0.05 * self.T * min(self.arrivals))))

    def update(self):
        update_start = time.perf_counter()
        # 更新参数后，重新分类物品
        self.classify_items()
        # 重新求解GAPRR模型
        self.solve_GAPRR_model()
        # 计算数据集相关参数
        self.calculate_gammas()
        self.calculate_resource_crowd()
        self.calculate_lp_lower_bound()
        self.calculate_sample_gap()
        # 更新资源分类
        self.resource_large, self.resource_small = self.classify_resource()
        self.resource_large_modified, self.resource_small_modified = self.classify_resource(modified=True)
        self._record_timing('parameter_update', time.perf_counter() - update_start)

    def update_estimated_arrivals(self, estimated_arrivals=None, planning_horizon=None):
        update_start = time.perf_counter()
        # 更新estimated_arrivals, 采样算法使用剩余规划期 T'=(1-alpha)T
        if estimated_arrivals is not None:
            self.estimated_arrivals = np.asarray(estimated_arrivals, dtype=float)
            if planning_horizon is not None:
                self.T = int(planning_horizon)
            self.total_arrivals = float(np.sum(self.estimated_arrivals))

            # # 使用估计到达率和 T' 重新求解 GAP-RR
            self.solve_GAPRR_model()
            # x 改变后，刷新所有依赖 x 的参数
            self.calculate_gammas()
            self.resource_large, self.resource_small = self.classify_resource()
            self.resource_large_modified, self.resource_small_modified = self.classify_resource(modified=True)
        self._record_timing('parameter_update_estimated_arrivals', time.perf_counter() - update_start)





class ParameterGenerator:
    def __init__(self, num_resources=10, num_items=9, degree=6, max_gamma=0.7, resource_crowd=2, seed=0, T = 10000, total_arrival=1):
        self.parameter = None
        self.num_resources = num_resources
        self.degree = degree
        self.num_items = num_items
        self.T = T
        self.max_gamma = max_gamma
        self.resource_crowd = resource_crowd
        self.seed = seed
        self.capacity_range = None
        self.profit_range = None
        self.size_range = None
        self.duration_range = None
        self.arrival_rate_range = None
        self.total_arrival_rate = total_arrival
        self.adjusted = True
        self.adjusted_for_gamma = False
        np.random.seed(self.seed)

    def update_parameter_range(self, capacity_range=None, profit_range=None, size_range=None, duration_range=None,):
        if capacity_range is None:
            capacity_range = (99, 100)
        if profit_range is None:
            profit_range = (1, 2)
        mean_capacity = np.mean(capacity_range)
        if size_range is None:
            size_range = [(int(mean_capacity) / 20, int(mean_capacity) / 3), (int(mean_capacity) / 3, int(mean_capacity / 2)), (int(mean_capacity / 2), int(mean_capacity))]
        if duration_range is None:
            # duration_range = [(int(self.T * 0.002), int(self.T * 0.003)), (int(self.T * 0.005), int(self.T * 0.006)), (int(self.T * 0.008), int(self.T * 0.01))]
            if self.max_gamma > 0.5:  
                duration_range = [(int(40 / (2 * self.max_gamma + 1)),int(120 / (2 * self.max_gamma + 1))),
                                  (24,72),
                                  (60, 180)]
            elif self.max_gamma < 0.3333:
                duration_range = [(24,72),
                                  (24,72),
                                  (int(20 / self.max_gamma),int(60 / self.max_gamma))]
            else:
                duration_range = [(int(60 / (3 * self.max_gamma + 1)),int(180 / (3 * self.max_gamma + 1))),
                                  (int(60 / (3 * self.max_gamma + 1)),int(180 / (3 * self.max_gamma + 1))),
                                  (60, 180)]

        self.capacity_range = capacity_range
        self.profit_range = profit_range
        self.size_range = size_range
        self.duration_range = duration_range
        self.arrival_rate_range = (0.01,1)

    def generate_parameter(self, set_ratio = None, enforce_max_gamma=True):

        # 随机生成资源容量
        capacities = [np.random.randint(*self.capacity_range) for _ in range(self.num_resources)]
        profit_check = False
        profits = np.round(np.random.uniform(*self.profit_range, (self.num_resources, self.num_items)), 2).tolist()
        while not profit_check:
            # 随机生成利润，后续可赋零表示不连通
            profits = np.round(np.random.uniform(*self.profit_range, (self.num_resources, self.num_items)), 2).tolist()
            # 每个物品随机保留degree个资源的利润
            for j in range(self.num_items):
                drops = np.random.choice([i for i in range(self.num_resources)], self.num_resources - self.degree, replace=False)
                for i in drops:
                    profits[i][j] = 0
            profit_check = self.profit_check(profits)
        # 依据最大gamma生成大中小物品的比例
        if set_ratio is None:
            if self.max_gamma > 0.5:
                ratio = [1,1,1]
            elif self.max_gamma < 0.3333:
                ratio = [1,0,0]
            else:
                ratio = [1,1,0]
        else:
            ratio = set_ratio

        num_small_item = int(self.num_items * ratio[0] / sum(ratio))
        num_medium_item = int(self.num_items * ratio[1] / sum(ratio))
        num_large_item = int(self.num_items * ratio[2] / sum(ratio))

        sizes_small = [np.random.randint(*self.size_range[0]) for _ in range(num_small_item)]
        sizes_medium = [np.random.randint(*self.size_range[1]) for _ in range(num_small_item, num_small_item + num_medium_item)]
        sizes_large = [np.random.randint(*self.size_range[2]) for _ in range(num_small_item + num_medium_item, self.num_items)]

        sizes = [*sizes_small, *sizes_medium, *sizes_large]

        if enforce_max_gamma:
            self.adjusted_for_gamma = self.modify_parameter_for_gamma(capacities, profits, sizes, method='replace')
            while not self.adjusted_for_gamma:
                self.adjusted_for_gamma = self.modify_parameter_for_gamma(capacities, profits, sizes, method='random')


        durations_small = [np.random.randint(*self.duration_range[2]) for _ in range(num_small_item)]
        durations_medium = [np.random.randint(*self.duration_range[1]) for _ in range(num_small_item, num_small_item + num_medium_item)]
        durations_large = [np.random.randint(*self.duration_range[0]) for _ in range(num_small_item + num_medium_item, self.num_items)]

        durations = [*durations_small, *durations_medium, *durations_large]

        # for index, size in enumerate(sizes):
        #     durations[index] = int(self.resource_crowd * sum(capacities) / size / self.total_arrival_rate )



        # # 默认到达率均匀分布
        # arrival_rates = np.array([1 / self.num_items for _ in range(self.num_items)])

        # for _ in range(self.num_items):
        #     if _ < num_small_item:
        #         arrival_rates[_] *= 1
        #     elif _ < num_small_item + num_medium_item:
        #         arrival_rates[_] *= 1
        #     else:
        #         arrival_rates[_] *= 1

        # # 随机到达率（推荐）
        # # arrival_rates = np.random.dirichlet(np.ones(self.num_items))

        # #成比例生成arrival_rates
        # arrival_rates = arrival_rates / sum(arrival_rates) * self.total_arrival_rate

        # 每种 item 的相对到达比例
        q = np.ones(self.num_items) / self.num_items

        # 在固定 size、duration、capacity 的情况下，
        # 通过 total arrival rate 控制 resource crowdedness rho
        average_resource_demand = sum(q[j] * sizes[j] * durations[j] for j in range(self.num_items))
        target_total_arrival_rate = (self.resource_crowd * sum(capacities) / average_resource_demand)
        arrival_rates = q * target_total_arrival_rate


        # for i in range(self.num_resources):
        #     for j in range(self.num_items):
        #         if profits[i][j] > 0:
        #             profits[i][j] = sizes[j] * durations[j]
        #             # profits[i][j] = 1
        #             # profits[i][j] = sizes[j]
        #             if sizes[j] > 2/3 * capacities[i]:
        #                 # profits[i][j] *= 2
        #                 profits[i][j] *= 1
        #
        #             elif sizes[j] > 1/2 * capacities[i]:
        #                 profits[i][j] *= 1
        #                 profits[i][j] *= 1
        #
        #             elif sizes[j] > 1/3 * capacities[i]:
        #                 profits[i][j] *= 1
        #                 profits[i][j] *= 1
        #             elif sizes[j] > 1/4 * capacities[i]:
        #                 profits[i][j] *= 1
        #             else:
        #                 profits[i][j] *= 1



        self.parameter = Parameter()
        self.parameter.set_parameters(capacities, profits, sizes, durations, arrival_rates, degree=self.degree)
        self.parameter.ratio = ratio
        self.parameter.T = self.T

        self.parameter.update()

        # modified = self.modify_parameter_for_resource_crowd(resource_crowd=self.resource_crowd, total_arrival=self.total_arrival_rate)

        return self.parameter, True


    def modify_parameter_for_gamma(self, capacities, profits, sizes, method='random'):
        # 生成参数后，调整参数使得gamma符合要求

        cur_gamma = -1
        cur_i = -1
        cur_j = -1
        for i in range(self.num_resources):
            for j in range(self.num_items):
                if profits[i][j] > 0:
                    if sizes[j] / capacities[i] > cur_gamma:
                        cur_gamma = sizes[j] / capacities[i]
                        cur_i = i
                        cur_j = j

        cur_gamma = round(cur_gamma, 4)
        if abs(cur_gamma - self.max_gamma) > 0.001:
            # 降低gamma
            if method != 'random':
                sizes[cur_j] = round(self.max_gamma * capacities[cur_i],2)
            else:
                if self.max_gamma > 0.5:
                    sizes[cur_j] = np.random.randint(int(0.5 * capacities[cur_i]), int(self.max_gamma * capacities[cur_i]))
                elif self.max_gamma < 0.3333:
                    sizes[cur_j] = np.random.randint(1, int(self.max_gamma * capacities[cur_i]))
                else:
                    sizes[cur_j] = np.random.randint(int(0.3333 * capacities[cur_i]), int(self.max_gamma * capacities[cur_i]))

            return False
        return True


    def modify_parameter_for_resource_crowd(self, resource_crowd=3, total_arrival=1):
        # 生成参数后，调整参数使得资源紧张程度符合要求
        from solver import Solver
        LP_solver = Solver(self.parameter)
        LP_solver.load_lambda_model(resource_crowd=resource_crowd, total_arrival=total_arrival)
        x, solve_success = LP_solver.solve_lambda(_print=False)
        if solve_success:
            self.parameter.arrivals = x
            self.parameter.estimated_arrivals = x.copy()
            self.parameter.update()
        else:
            # print('lambda求解失败')
            return False
        return True

    def profit_check(self, profits, print_check=False):
        for i in range(self.num_resources):
            if np.sum(profits[i]) == 0 :
                if print_check:
                    print('资源', i, '的利润全为0')
                return False
        return True

    def save_to_file(self, file_path='test_params/'):
        # 将parameter保存成json文件
        capacities = self.parameter.capacities.tolist() if isinstance(self.parameter.capacities,
                                                                      np.ndarray) else self.parameter.capacities
        profits = self.parameter.profits.tolist() if isinstance(self.parameter.profits,
                                                                np.ndarray) else self.parameter.profits
        sizes = self.parameter.sizes.tolist() if isinstance(self.parameter.sizes, np.ndarray) else self.parameter.sizes
        durations = self.parameter.durations.tolist() if isinstance(self.parameter.durations,
                                                                    np.ndarray) else self.parameter.durations
        arrivals = self.parameter.arrivals.tolist() if isinstance(self.parameter.arrivals,
                                                                  np.ndarray) else self.parameter.arrivals
        filename = (
            file_path + f'max_gamma_{self.max_gamma}_resource_crowd_{self.resource_crowd}_'
            f'num_resources_{self.num_resources}_num_items_{self.num_items}_degree_{self.degree}_T_{self.T}_ratio_{self.parameter.ratio[0]}_total_arrival_{self.total_arrival_rate}.json'
        )

        with open(filename, 'w') as f:
            json.dump({
                "capacities": capacities,
                "sizes": sizes,
                "durations": durations,
                "arrival_rates": arrivals,
                "T": self.T,
                "profits": profits,
                "degree": self.degree,
                "ratio": self.parameter.ratio,
                "small_items": self.parameter.small_items,
                "medium_items": self.parameter.medium_items,
                "large_items": self.parameter.large_items

            }, f, indent=4)
        return filename
