import json
import numpy as np
import tqdm
import os

from parameter import Parameter, ParameterGenerator

# 生成参数
gammas = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
resource_crowds = [0.5, 1, 1.5, 2]
degrees = [2, 4, 6, 8, 10]
num_items = [6, 9, 12, 15, 18]
Ts = [_ for _ in range(500, 50001, 500)]
total_arrivals = [0.75, 1, 1.25]
ratios = [[0,0,9], [1,1,7],[2,2,5],[3,3,3],[4,4,1],[5,4,0]]

num_test = 5
iteration = 0
randomness = 1
parameter_gen = ParameterGenerator(num_items=9, seed=3123108011,
                                       max_gamma=0.6,
                                       resource_crowd=1, degree=6, T=10000, total_arrival=1)

ratio = [2,2,5]
generated_parameter, resource_crowd_check = parameter_gen.generate_parameter(set_ratio=ratio)
parameter_gen.save_to_file(file_path=f'params/')
# for gamma in tqdm.tqdm(gammas):
#     parameter_gen.max_gamma = gamma
#     for _ in range(num_test):
#         generated_parameter, resource_crowd_check = parameter_gen.generate_parameter(set_ratio=ratio)
#         if not os.path.exists(f'params/gamma变化/{_}/'):
#             os.makedirs(f'params/gamma变化/{_}/')
#         parameter_gen.save_to_file(file_path=f'params/gamma变化/{_}/')

# for degree in tqdm.tqdm(degrees):
#     parameter_gen.degree = degree
#     for _ in range(num_test):
#         generated_parameter, resource_crowd_check = parameter_gen.generate_parameter(set_ratio=ratio)
#         if not os.path.exists(f'params/degree变化/{_}/'):
#             os.makedirs(f'params/degree变化/{_}/')
#         parameter_gen.save_to_file(file_path=f'params/degree变化/{_}/')
#
# parameter_gen.degree = 6

# for ratio_ in tqdm.tqdm(ratios):
#     for _ in range(num_test):
#         generated_parameter, resource_crowd_check = parameter_gen.generate_parameter(set_ratio=ratio_)
#         if not os.path.exists(f'params/ratio变化/{_}/'):
#             os.makedirs(f'params/ratio变化/{_}/')
#         parameter_gen.save_to_file(file_path=f'params/ratio变化/{_}/')
#
#
for num_item in tqdm.tqdm(num_items):
    parameter_gen.num_items = num_item
    for _ in range(num_test):
        generated_parameter, resource_crowd_check = parameter_gen.generate_parameter(set_ratio=ratio)
        if not os.path.exists(f'params/物品数变化/{_}/'):
            os.makedirs(f'params/物品数变化/{_}/')
        parameter_gen.save_to_file(file_path=f'params/物品数变化/{_}/')
#
# parameter_gen.num_items = 9
#
# for resource_crowd in tqdm.tqdm(resource_crowds):
#     parameter_gen.resource_crowd = resource_crowd
#     for _ in range(num_test):
#         generated_parameter, resource_crowd_check = parameter_gen.generate_parameter(set_ratio=ratio)
#         if not os.path.exists(f'params/resource变化/{_}/'):
#             os.makedirs(f'params/resource变化/{_}/')
#         parameter_gen.save_to_file(file_path=f'params/resource变化/{_}/')
#
# parameter_gen.resource_crowd = 1



# for T in tqdm.tqdm(Ts):
#     parameter_gen.T = T
#     # parameter_gen.max_gamma = 0.6
#     for _ in range(num_test):
#         generated_parameter, resource_crowd_check = parameter_gen.generate_parameter(set_ratio=ratio)
#         if not os.path.exists(f'params/T变化/{_}/'):
#             os.makedirs(f'params/T变化/{_}/')
#         parameter_gen.save_to_file(file_path=f'params/T变化/{_}/')

# for _ in range(num_test):
#     generated_parameter, resource_crowd_check = parameter_gen.generate_parameter()
#     if resource_crowd_check:
#         print("生成参数成功")
#         print("resource_crowd_limit:", generated_parameter.resource_crowd_limit)
#         print("gamma:", generated_parameter.gamma)
#         # 如果文件夹不存在则创建
#         if not os.path.exists(f'params/alpha变化/{_}/'):
#             os.makedirs(f'params/alpha变化/{_}/')
#         parameter_gen.save_to_file(file_path=f'params/alpha变化/{_}/')
#     else:
#         iteration = iteration + 1
#
#         print("生成参数失败，重新生成,循环第", iteration, "次")
#
#
# for total_arrival in total_arrivals:
#     for ratio in ratios:
#         resource_crowd_check = False
#         for _ in range(num_test):
#             resource_crowd_check = False
#             while not resource_crowd_check:
#                 parameter_gen.total_arrival_rate = total_arrival
#                 generated_parameter, resource_crowd_check = parameter_gen.generate_parameter(set_ratio=ratio)
#                 if resource_crowd_check:
#                     print("生成参数成功")
#                     print("resource_crowd_limit:", generated_parameter.resource_crowd_limit)
#                     print("gamma:", generated_parameter.gamma)
#                     # 如果文件夹不存在则创建
#                     if not os.path.exists(f'params/ratio变化/{_}/'):
#                         os.makedirs(f'params/ratio变化/{_}/')
#                     parameter_gen.save_to_file(file_path=f'params/ratio变化/{_}/')
#                 else:
#                     iteration = iteration + 1
#
#                     print("生成参数失败，重新生成,循环第", iteration, "次")
#
#
#
# for T in Ts:
#     resource_crowd_check = False
#     for _ in range(num_test):
#         resource_crowd_check = False
#         while not resource_crowd_check:
#             parameter_gen.T = T
#             parameter_gen.total_arrival_rate = 1
#
#             generated_parameter, resource_crowd_check = parameter_gen.generate_parameter()
#             if resource_crowd_check:
#                 print("生成参数成功")
#                 print("resource_crowd_limit:", generated_parameter.resource_crowd_limit)
#                 print("gamma:", generated_parameter.gamma)
#                 # 如果文件夹不存在则创建
#                 if not os.path.exists(f'params/T变化/{_}/'):
#                     os.makedirs(f'params/T变化/{_}/')
#                 parameter_gen.save_to_file(file_path=f'params/T变化/{_}/')
#             else:
#                 iteration = iteration + 1
#                 print("resource_crowd_limit:", generated_parameter.resource_crowd_limit)
#                 print("生成参数失败，重新生成,循环第", iteration, "次")
#
# for total_arrival in total_arrivals:
#     for gamma in gammas:
#         resource_crowd_check = False
#         for _ in range(num_test):
#             resource_crowd_check = False
#             while not resource_crowd_check:
#                 parameter_gen.T = 1000
#                 parameter_gen.max_gamma = gamma
#                 parameter_gen.total_arrival_rate = total_arrival
#                 generated_parameter, resource_crowd_check = parameter_gen.generate_parameter()
#                 if resource_crowd_check:
#                     print("生成参数成功")
#                     print("resource_crowd_limit:", generated_parameter.resource_crowd_limit)
#                     print("gamma:", generated_parameter.gamma)
#                     print("resource_crowd:", generated_parameter.resource_crowd)
#                     print("max_gamma:", generated_parameter.theoretical_gamma)
#                     # 如果文件夹不存在则创建
#                     if not os.path.exists(f'params/gamma变化/{_}/'):
#                         os.makedirs(f'params/gamma变化/{_}/')
#                     parameter_gen.save_to_file(file_path=f'params/gamma变化/{_}/')
#                 else:
#                     iteration = iteration + 1
#
#                     print("生成参数失败，重新生成,循环第", iteration, "次")
#
#
# for total_arrival in total_arrivals:
#     for degree in degrees:
#         print("开始生成参数")
#         iteration = 0
#         for _ in range(num_test):
#             resource_crowd_check = False
#             while not resource_crowd_check:
#                 parameter_gen.degree = degree
#                 parameter_gen.num_items = 9
#                 parameter_gen.max_gamma = 0.8
#                 parameter_gen.total_arrival_rate = total_arrival
#                 generated_parameter, resource_crowd_check = parameter_gen.generate_parameter()
#                 if resource_crowd_check:
#                     print("生成参数成功")
#                     # 如果文件夹不存在则创建
#                     if not os.path.exists(f'params/degree变化/{_}/'):
#                         os.makedirs(f'params/degree变化/{_}/')
#                     parameter_gen.save_to_file(file_path=f'params/degree变化/{_}/')
#                 else:
#                     iteration = iteration + 1
#
#                     print("生成参数失败，重新生成,循环第", iteration, "次")
#
    for num_item in num_items:
        print("开始生成参数")
        iteration = 0
        for _ in range(num_test):
            resource_crowd_check = False
            while not resource_crowd_check:
                parameter_gen.degree = 6
                parameter_gen.num_items = num_item
                parameter_gen.max_gamma = 0.8
                generated_parameter, resource_crowd_check = parameter_gen.generate_parameter()
                if resource_crowd_check:
                    print("生成参数成功")
                    # 如果文件夹不存在则创建
                    if not os.path.exists(f'params/物品数变化/{_}/'):
                        os.makedirs(f'params/物品数变化/{_}/')
                    parameter_gen.save_to_file(file_path=f'params/物品数变化/{_}/')
                else:
                    iteration = iteration + 1

                    print("生成参数失败，重新生成,循环第", iteration, "次")
#
# for total_arrival in total_arrivals:
#     for resource_crowd in resource_crowds:
#         resource_crowd_check = False
#         for _ in range(num_test):
#             resource_crowd_check = False
#             while not resource_crowd_check:
#                 parameter_gen.num_items = 9
#                 parameter_gen.max_gamma = 0.8
#                 parameter_gen.degree = 6
#                 parameter_gen.T = 1000
#                 parameter_gen.total_arrival_rate = total_arrival
#                 parameter_gen.resource_crowd = resource_crowd
#                 generated_parameter, resource_crowd_check = parameter_gen.generate_parameter()
#                 if resource_crowd_check:
#                     print("生成参数成功")
#                     # 如果文件夹不存在则创建
#                     if not os.path.exists(f'params/resource变化/{_}/'):
#                         os.makedirs(f'params/resource变化/{_}/')
#                     parameter_gen.save_to_file(file_path=f'params/resource变化/{_}/')
#                 else:
#                     iteration = iteration + 1
#
#                     print("生成参数失败，重新生成,循环第", iteration, "次")
