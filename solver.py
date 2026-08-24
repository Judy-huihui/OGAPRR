import json
import numpy as np
import random
import time
import gurobipy as gp
from gurobipy import GRB
from parameter import Parameter
from sequence import Sequence
class Solver:
    def __init__(self, parameter: Parameter, timing_callback=None):
        self.parameter = parameter
        self.timing_callback = timing_callback
        self.I = range(parameter.num_resources)
        self.J = range(parameter.num_items)
        self.T = parameter.T
        self.capacities = parameter.capacities
        self.profits = parameter.profits
        self.sizes = parameter.sizes
        self.durations = parameter.durations
        # for _ in range(parameter.num_items):
        #     if parameter.arrivals[_] != parameter.estimated_arrivals[_]:
        #         print('Warning: Arrival rates do not match estimated arrivals for item', _)
        self.arrival_rates = parameter.estimated_arrivals
        self.small_items = parameter.small_items
        self.medium_items = parameter.medium_items
        self.large_items = parameter.large_items
        self.GAPRR_model = None
        self.opt_model = None
        self.lambda_model = None

    def _record_timing(self, stage, elapsed_seconds):
        if self.timing_callback is not None:
            self.timing_callback(stage, elapsed_seconds)

    def load_lambda_model(self, resource_crowd=2, total_arrival=1):
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)
            env.start()

            # Create model
            model = gp.Model("Lambda", env=env)
            model.setParam('OutputFlag', 0)

            # 决策变量 x[j] 表示物品j的到达率
            x = {}
            for j in self.J:
                x[j] = model.addVar(vtype=GRB.CONTINUOUS, name=f"x_{j}",lb=0.03, ub=1)

            # 目标函数：最小化到达率的L2正则化
            model.setObjective(gp.quicksum(x[j] * x[j] for j in self.J),GRB.MINIMIZE)

            # 约束：所有物品的到达率和为1
            model.addConstr(gp.quicksum(x[j] for j in self.J) == total_arrival, name="sum_of_arrival_rates")
            # 约束：满足资源紧张程度的约束
            model.addConstr(gp.quicksum(x[j] * self.parameter.sizes[j] * self.parameter.durations[j] for j in self.J) ==
                            resource_crowd * gp.quicksum(self.parameter.capacities), name="sum_of_sizes")
            self.lambda_model = model

    def load_GAPRR_model(self):
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)
            env.start()
            # Create model
            model = gp.Model("GAP-RR", env=env)
            model.setParam('OutputFlag', 0)

            # Decision variables: x[i][j] = number of item type j assigned to resource i
            x = {}
            for i in self.I:
                for j in self.J:
                    x[i, j] = model.addVar(vtype=GRB.CONTINUOUS, name=f"x_{i}_{j}",lb=0)

            # Objective: Maximize total profit
            model.setObjective(
                gp.quicksum(self.profits[i][j] * x[i, j] for i in self.I for j in self.J),
                GRB.MAXIMIZE
            )

            # Constraints
            # 1. Total assignments per item type <= arrival rate * T
            for j in self.J:
                model.addConstr(
                    gp.quicksum(x[i, j] for i in self.I) <= self.arrival_rates[j] * self.T,
                    name=f"item_arrival_{j}"
                )

            # 2. Total capacity consumption per resource <= capacity * T
            for i in self.I:
                model.addConstr(
                    gp.quicksum(self.sizes[j] * self.durations[j] * x[i, j] for j in self.J) <= self.capacities[i] * self.T,
                    name=f"resource_capacity_{i}"
                )

            # 3. Limit on large items per resource
            for i in self.I:
                model.addConstr(
                    gp.quicksum(self.durations[j] * x[i, j] for j in self.large_items[i]) <= self.T,
                    name=f"large_items_{i}"
                )
            # 4. Limit on large + medium items per resource
            for i in self.I:
                model.addConstr(
                    gp.quicksum(self.durations[j] * x[i, j] for j in self.medium_items[i] + self.large_items[i]) <= 2 * self.T,
                    name=f"medium_large_items_{i}"
                )
            self.GAPRR_model = model

    def load_OPT_model(self, arrival_seq: Sequence):
        with gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)
            env.start()
            # Create model
            model = gp.Model("OPT", env=env)

            model.setParam('OutputFlag', 0)

            # 决策变量， x[n] 第n个到来的物品是否分配
            x = {}
            for n in range(arrival_seq.total_item):
                x[n] = model.addVar(vtype=GRB.BINARY, name=f"x_{n}")

            # 决策变量， y[n][j] 第n个到来的物品是否分配给第j个资源
            y = {}
            for n in range(arrival_seq.total_item):
                for i in self.I:
                    y[n, i] = model.addVar(vtype=GRB.BINARY, name=f"y_{n}_{i}")

            # Objective: Maximize total profit
            model.setObjective(
                gp.quicksum(self.profits[i][arrival_seq.arrival_item[n]] * y[n, i] for n in range(arrival_seq.total_item) for i in self.I),
                GRB.MAXIMIZE
            )

            # Constraints
            # 1. Each item is assigned to exactly one resource
            for n in range(arrival_seq.total_item):
                model.addConstr(
                    gp.quicksum(y[n, j] for j in self.I) == x[n],
                    name=f"item_assignment_{n}"
                )

            # 2. 每个时间点的资源消耗不超过容量
            affected_T = [[] for _ in range(self.T)]
            for n in range(arrival_seq.total_item):
                item_start_time = int(arrival_seq.arrival_time[n])
                item_end_time = item_start_time + self.durations[arrival_seq.arrival_item[n]]
                for t in range(item_start_time, item_end_time):
                    if t < self.T:
                        affected_T[t].append(n)
            for t in range(self.T):
                for i in self.I:
                    model.addConstr(
                        gp.quicksum(y[n, i] * self.sizes[arrival_seq.arrival_item[n]] for n in affected_T[t]) <= self.capacities[i],
                        name=f"resource_capacity_{t}_{i}"
                    )
            self.opt_model = model


    def solve_lambda(self, _print=False):
        optimize_start = time.perf_counter()
        self.lambda_model.optimize()
        self._record_timing('solver_optimize_lambda', time.perf_counter() - optimize_start)

        if _print:
            if self.lambda_model.status == GRB.OPTIMAL:
                print("已找到最优解")
                for j in self.J:
                    print(f"Item {j} arrival rate: ", self.lambda_model.getVarByName(f"x_{j}").x)
                print('Objective Value:', f"{self.lambda_model.objVal:.2f}")
            else:
                print("未找到最优解")
        # 将模型求出的解转换为numpy数组
        if self.lambda_model.status == GRB.OPTIMAL:
            return np.array([self.lambda_model.getVarByName(f"x_{j}").x for j in self.J]), True
        else:
            return None, False
        
    def solve_GAPRR(self, _print=False):
        optimize_start = time.perf_counter()
        self.GAPRR_model.optimize()
        self._record_timing('solver_optimize_gaprr', time.perf_counter() - optimize_start)

        if _print:
            if self.GAPRR_model.status == GRB.OPTIMAL:
                print("已找到最优解")
                for i in self.I:
                    for j in self.J:
                        if self.GAPRR_model.getVarByName(f"x_{i}_{j}").x > 0:
                            print(f"Resource {i} assigned to item {j}: ", self.GAPRR_model.getVarByName(f"x_{i}_{j}").x)
                print('Objective Value:', f"{self.GAPRR_model.objVal:.2f}")
        # 将模型求出的解转换为numpy数组
        return np.array([[self.GAPRR_model.getVarByName(f"x_{i}_{j}").x for j in self.J] for i in self.I]), self.GAPRR_model.objVal

    def solve_OPT(self, _print=False, time_limit=25):
        # 设置最多求解时间
        self.opt_model.setParam('TimeLimit', time_limit)
        # 求解
        optimize_start = time.perf_counter()
        self.opt_model.optimize()
        self._record_timing('solver_optimize_opt', time.perf_counter() - optimize_start)
        if _print:
            # 输出目标函数值
            print('Objective Upperbound:', f"{self.opt_model.objBound:.2f}")
        return {
            "status": self.opt_model.Status,
            "upper_bound": self.opt_model.ObjBound,
            "incumbent": (
                self.opt_model.ObjVal
                if self.opt_model.SolCount > 0
                else None
            ),
            "mip_gap": (
                self.opt_model.MIPGap
                if self.opt_model.SolCount > 0
                else None
            ),
        }
