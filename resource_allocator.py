import time

import numpy as np
from parameter import Parameter
class Allocator:
    def __init__(self, parameter:Parameter):
        # 持续更新的变量
        self.cur_item = None
        self.cur_item_arrival_rate = None
        self.cur_item_size = None
        self.cur_item_duration = None
        self.resource_level = None
        self.x_j = None
        # 整个阶段不变
        self.profits = parameter.profits
        self.capacity = parameter.capacities
        self.T = parameter.T
        self.gamma = parameter.gamma
        self.gamma_ls = parameter.gamma_ls
        self.gamma_ls_modified = parameter.gamma_ls_modified
        self.item_large = parameter.large_items[0]
        self.item_medium = parameter.medium_items[0]
        self.item_small = parameter.small_items[0]
        self.resource_large = parameter.resource_large
        self.resource_small = parameter.resource_small
        self.resource_large_modified = parameter.resource_large_modified
        self.resource_small_modified = parameter.resource_small_modified
        self.resource_level_all = [parameter.capacities.copy() for _ in range(int(parameter.T) + 1)]
        self.reward = 0
        # 用-1表示不接受，其他数字表示接受的资源
        self.res_accepted = []


    # def update_item(self, parameter:Parameter, item_index, arrival_time):
    #     self.cur_item = item_index
    #     self.cur_item_arrival_rate = parameter.arrivals[item_index]
    #     self.cur_item_size = parameter.sizes[item_index]
    #     self.cur_item_duration = parameter.durations[item_index]
    #     self.x_j = parameter.x[:, item_index]
    #     self.resource_level = self.resource_level_all[int(arrival_time)]

    def update_item(self, parameter: Parameter, item_index, arrival_time,
                    item_size=None, item_duration=None):
        self.cur_item = item_index
        self.cur_item_arrival_rate = parameter.estimated_arrivals[item_index]

        # 如果传了真实 job 的值，就优先用真实值
        if item_size is None:
            self.cur_item_size = parameter.sizes[item_index]
        else:
            self.cur_item_size = item_size

        if item_duration is None:
            self.cur_item_duration = parameter.durations[item_index]
        else:
            self.cur_item_duration = item_duration

        self.x_j = parameter.x[:, item_index]
        self.resource_level = self.resource_level_all[int(arrival_time)]

    def allocate_by_greedy(self, method='first_fit'):

        target_resource = None
        match method:
            case 'first_fit':
                for i in range(len(self.resource_level)):
                    if self.resource_level[i] >= self.cur_item_size:
                        target_resource = i
                        break
            case 'best_fit':
                min_diff = np.inf
                for i in range(len(self.resource_level)):
                    if self.resource_level[i] >= self.cur_item_size:
                        diff = self.resource_level[i] - self.cur_item_size
                        if diff < min_diff:
                            min_diff = diff
                            target_resource = i
            case 'best_profit_space':
                max_diff = -np.inf
                for i in range(len(self.resource_level)):
                    if self.resource_level[i] >= self.cur_item_size:
                        left_space = self.resource_level[i] - self.cur_item_size
                        profit = self.profits[i][self.cur_item]
                        diff = profit / left_space
                        if diff > max_diff:
                            max_diff = diff
                            target_resource = i
            case 'best_profit':
                max_profit = -np.inf
                for i in range(len(self.resource_level)):
                    if self.resource_level[i] >= self.cur_item_size:
                        profit = self.profits[i][self.cur_item]
                        if profit > max_profit:
                            max_profit = profit
                            target_resource = i
        return target_resource

    def allocate_by_lp(self):
        target_resource = None
        if self.cur_item_arrival_rate <= 0:
            return None
        # 补充一个额外的资源，表示不分配给任何资源
        resources = np.arange(len(self.resource_level) + 1)
        p = self.x_j / (self.cur_item_arrival_rate * self.T)
        # 避免由精度问题出现负数
        p = np.append(p, max(0, 1 - np.sum(p)))
        # 把p中小于0的设置为0
        p = np.where(p < 0, 0, p)

        p = p / np.sum(p)
        # 按照概率分配资源
        random_resource = np.random.choice(resources, p=p)
        if random_resource < len(self.resource_level):
            # 不是额外资源
            if self.resource_level[random_resource] >= self.cur_item_size:
                # 资源容量足够
                target_resource = random_resource
        return target_resource

    def allocate_by_gamma_threshold(self):
        target_resource = None
        if self.cur_item_arrival_rate <= 0:
            return None
        # 补充一个额外的资源，表示不分配给任何资源
        resources = np.arange(len(self.resource_level) + 1)
        p = self.x_j / (self.cur_item_arrival_rate * self.T)
        # 避免由精度问题出现负数
        p = np.append(p, max(0, 1 - np.sum(p)))
        # 按照概率分配资源
        # 把p中小于0的设置为0
        p = np.where(p < 0, 0, p)

        p = p / np.sum(p)

        random_resource = np.random.choice(resources, p=p)
        if random_resource < len(self.resource_level):
            # 不是额外资源
            if self.resource_level[random_resource] >= self.gamma[random_resource] * self.capacity[random_resource]:
                # 资源容量足够
                target_resource = random_resource
        return target_resource

    def allocate_by_large_small(self, modified = False):
        target_resource = None
        if self.cur_item_arrival_rate <= 0:
            return None
        # 补充一个额外的资源，表示不分配给任何资源
        resources = np.arange(len(self.resource_level) + 1)
        p = self.x_j / (self.cur_item_arrival_rate * self.T)
        # 避免由精度问题出现负数
        p = np.append(p, max(0, 1 - np.sum(p)))
        # 把p中小于0的设置为0
        p = np.where(p < 0, 0, p)

        p = p / np.sum(p)
        # 按照概率分配资源
        random_resource = np.random.choice(resources, p=p)

        if not modified:
            # 把fix_gamma 中大于0.5的设置为0.5
            fix_gamma = [min(0.5, gamma) for gamma in self.gamma_ls]
            resource_large = self.resource_large
            resource_small = self.resource_small
            item_large = self.item_large
            item_small = self.item_small + self.item_medium

            # 根据当前时间戳设置随机种子

        else:
            fix_gamma = [min(1 / 3.0, gamma) for gamma in self.gamma_ls_modified]
            resource_large = self.resource_large_modified
            resource_small = self.resource_small_modified
            item_large = self.item_large + self.item_medium
            item_small = self.item_small

        # 处理大物品的情况，有空间就放，大物品的资源归属于resource_large
        # if random_resource in resource_large:
        if random_resource in resource_large and self.cur_item in item_large:
            if self.resource_level[random_resource] >= fix_gamma[random_resource] * self.capacity[random_resource] or self.resource_level[random_resource] >= self.cur_item_size:
            # if self.resource_level[random_resource] >= fix_gamma[random_resource] * self.capacity[random_resource] and self.resource_level[random_resource] >= self.cur_item_size:
            # if self.resource_level[random_resource] >= self.cur_item_size:
                target_resource = random_resource
        # elif random_resource in resource_small:
        elif random_resource in resource_small and self.cur_item in item_small:
         # 处理小物品的情况，有空间就放，小物品的资源归属于resource_small
            if self.resource_level[random_resource] >= fix_gamma[random_resource] * self.capacity[random_resource] and self.resource_level[random_resource] >= self.cur_item_size:
                target_resource = random_resource
        return target_resource




    def update_resource_level_all(self, target_resource, arrival_time):
        duration = self.cur_item_duration
        if target_resource is not None:
            for t in range(int(arrival_time), int(arrival_time) + duration):
                if t <= self.T:
                    self.resource_level_all[t][target_resource] =  round(self.resource_level_all[t][target_resource] - self.cur_item_size, 2)

    def run(self, algorithm, parameter: Parameter, item_index, arrival_time,
            item_size=None, item_duration=None):
        self.update_item(
            parameter,
            item_index,
            arrival_time,
            item_size=item_size,
            item_duration=item_duration
        )


        target_resource = None
        match algorithm:
            case 'greedy-bp':
                target_resource = self.allocate_by_greedy(method='best_profit')
            case '/gamma-threshold':
                target_resource = self.allocate_by_gamma_threshold()
            case 'large-small':
                target_resource = self.allocate_by_large_small()
            case 'large-small-modified':
                target_resource = self.allocate_by_large_small(modified=True)
            case 'lp':
                target_resource = self.allocate_by_lp()
            case 'drop':
                target_resource = None
        self.update_resource_level_all(target_resource, arrival_time)
        if target_resource is not None:
            if parameter.profits[target_resource][item_index] > 0:
                self.reward += parameter.profits[target_resource][item_index]
                self.res_accepted.append(target_resource)
            else:
                target_resource = None
                self.res_accepted.append(-1)
        else:
            self.res_accepted.append(-1)
