import os
import tqdm

from parameter import Parameter
from simulation import Experiment

# for _ in tqdm.trange(20, desc="Folder Loop", position=0):
#     folder_path = f'params/ratio变化/{_}'
#     params_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
#     for file_name in tqdm.tqdm(params_files, desc="File Loop", position=1):
#         cur_params = Parameter()
#         cur_params.read_parameters(folder_path, file_name)
#         #
#         cur_experiment = Experiment(cur_params, experiment_n=20, calculate_upperbound=False)
#         cur_experiment.run_experiments(file_path='result/ratio变化的影响/',save_simulation=False)
#         cur_experiment.save_experiment(file_path='result/ratio变化的影响/')
#
# # 从params文件夹中读取文件参数
#
# for _ in tqdm.trange(20, desc="Folder Loop", position=0):
#     folder_path = f'params/T变化/{_}'
#     params_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
#     for file_name in tqdm.tqdm(params_files, desc="File Loop", position=1):
#         cur_params = Parameter()
#         cur_params.read_parameters(folder_path, file_name)
# #
#         cur_experiment = Experiment(cur_params, experiment_n=20, calculate_upperbound=False)
#         cur_experiment.run_experiments(file_path='result/T变化的影响/')
#         cur_experiment.save_experiment(file_path='result/T变化的影响/')
#

def main():
#     for _ in tqdm.trange(5, desc="Folder Loop", position=0):
#         folder_path = f'params/gamma变化/{_}'
#         params_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
#         for file_name in tqdm.tqdm(params_files, desc="File Loop", position=1):
#             cur_params = Parameter()
#             cur_params.read_parameters(folder_path, file_name)
#             cur_experiment = Experiment(
#                 cur_params,
#                 experiment_n=5,
#                 calculate_upperbound=False,
#                 enable_timing=False,
#             )
#             cur_experiment.run_experiments(
#                 file_path='result/gamma变化的影响/',
#                 save_simulation=False,
#                 parallel=True,
#                 n_jobs=8,
#             )
#             cur_experiment.save_experiment(file_path='result/gamma变化的影响/')


    # for _ in tqdm.trange(5, desc="Folder Loop", position=0):
    #     folder_path = f'params/degree变化/{_}'
    #     params_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
    #     for file_name in tqdm.tqdm(params_files, desc="File Loop", position=1):
    #         cur_params = Parameter()
    #         cur_params.read_parameters(folder_path, file_name)
    #         cur_experiment = Experiment(
    #             cur_params,
    #             experiment_n=5,
    #             calculate_upperbound=False,
    #             enable_timing=False,
    #         )
    #         cur_experiment.run_experiments(
    #             file_path='result/degree变化的影响/',
    #             save_simulation=False,
    #             parallel=True,
    #             n_jobs=8,
    #         )
    #         cur_experiment.save_experiment(file_path='result/degree变化的影响/')

    # for _ in tqdm.trange(20, desc="Folder Loop", position=0):
    #     folder_path = f'params/T变化/{_}'
    #     params_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
    #     for file_name in tqdm.tqdm(params_files, desc="File Loop", position=1):
    #         cur_params = Parameter()
    #         cur_params.read_parameters(folder_path, file_name)
    #         # if cur_params.T > 10005:
    #         #     continue
    #         cur_experiment = Experiment(
    #             cur_params,
    #             experiment_n=10,
    #             calculate_upperbound=False,
    #             enable_timing=False,
    #         )
    #         cur_experiment.run_experiments(
    #             file_path='result/T变化的影响/',
    #             save_simulation=False,
    #             parallel=True,
    #             n_jobs=8,
    #             alpha=0.15,
    #             estimate=False,
    #         )
    #         cur_experiment.save_experiment(file_path='result/T变化的影响/')

    for _ in tqdm.trange(10, desc="Folder Loop", position=0):
        folder_path = f'params/物品数变化/{_}'
        params_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
        for file_name in tqdm.tqdm(params_files, desc="File Loop", position=1):
            cur_params = Parameter()
            cur_params.read_parameters(folder_path, file_name)
            cur_experiment = Experiment(
                cur_params,
                experiment_n=10,
                calculate_upperbound=False,
                enable_timing=False,
            )
            cur_experiment.run_experiments(
                file_path='result/物品数变化的影响/',
                save_simulation=False,
                parallel=True,
                n_jobs=8,
            )
            cur_experiment.save_experiment(file_path='result/物品数变化的影响/')
    #
    #
    # for _ in tqdm.trange(5, desc="Folder Loop", position=0):
    #     folder_path = f'params/ratio变化/{_}'
    #     params_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
    #     for file_name in tqdm.tqdm(params_files, desc="File Loop", position=1):
    #         cur_params = Parameter()
    #         cur_params.read_parameters(folder_path, file_name)
    #         cur_experiment = Experiment(
    #             cur_params,
    #             experiment_n=5,
    #             calculate_upperbound=False,
    #             enable_timing=False,
    #         )
    #         cur_experiment.run_experiments(
    #             file_path='result/ratio变化的影响/',
    #             save_simulation=False,
    #             parallel=True,
    #             n_jobs=8,
    #         )
    #         cur_experiment.save_experiment(file_path='result/ratio变化的影响/')
    #
    # for _ in tqdm.trange(5, desc="Folder Loop", position=0):
    #     folder_path = f'params/resource变化/{_}'
    #     params_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
    #     for file_name in tqdm.tqdm(params_files, desc="File Loop", position=1):
    #         cur_params = Parameter()
    #         cur_params.read_parameters(folder_path, file_name)
    #         cur_experiment = Experiment(
    #             cur_params,
    #             experiment_n=5,
    #             calculate_upperbound=False,
    #             enable_timing=False,
    #         )
    #         cur_experiment.run_experiments(
    #             file_path='result/resource_crowd变化的影响/',
    #             save_simulation=False,
    #             parallel=True,
    #             n_jobs=8,
    #         )
    #         cur_experiment.save_experiment(file_path='result/resource_crowd变化的影响/')


if __name__ == '__main__':
    main()


# for _ in tqdm.trange(20, desc="Folder Loop", position=0):
#     folder_path = f'params/物品数变化/{_}'
#     params_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
#     for file_name in tqdm.tqdm(params_files, desc="File Loop", position=1)
# #
#         cur_experiment = Experiment(cur_params, experiment_n=20, calculate_upperbound=False)
#         cur_experiment.run_experiments(file_path='result/物品数变化的影响/', save_simulation=False)
#         cur_experiment.save_experiment(file_path='result/物品数变化的影响/')
# #
# #
# for _ in tqdm.trange(20, desc="Folder Loop", position=0):
#     folder_path = f'params/degree变化/{_}'
#     params_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
#     for file_name in tqdm.tqdm(params_files, desc="File Loop", position=1):
#         cur_params = Parameter()
#         cur_params.read_parameters(folder_path, file_name)
# #
#         cur_experiment = Experiment(cur_params, experiment_n=20, calculate_upperbound=False)
#         cur_experiment.run_experiments(file_path='result/degree变化的影响/',save_simulation=False)
#         cur_experiment.save_experiment(file_path='result/degree变化的影响/')
# # #
#
# for _ in tqdm.trange(20, desc="Folder Loop", position=0):
#     folder_path = f'params/resource变化/{_}'
#     params_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
#     for file_name in tqdm.tqdm(params_files, desc="File Loop", position=1):
#         cur_params = Parameter()
#         cur_params.read_parameters(folder_path, file_name)
# #
#         cur_experiment = Experiment(cur_params, experiment_n=20, calculate_upperbound=False)
#         cur_experiment.run_experiments(file_path='result/resource_crowd变化的影响/', save_simulation=False)
#         cur_experiment.save_experiment(file_path='result/resource_crowd变化的影响/')


# parameter_gen = ParameterGenerator(num_items=9, seed=3123108011,
#                                        max_gamma=0.8,
#                                        resource_crowd=2, degree=2, T=1000, total_arrival=1)
# parameter_gen.update_parameter_range()
# gammas = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
#
# res = pd.DataFrame(columns=['gamma','lp_lb'])
# for gamma in gammas:
#     parameter_gen.max_gamma = gamma
#     for _ in tqdm.trange(50, desc="Folder Loop", position=0):
#         resource_crowd_check = False
#         cur_params = None
#         while not resource_crowd_check:
#             generated_parameter, resource_crowd_check = parameter_gen.generate_parameter()
#             if resource_crowd_check:
#                 print("生成参数成功")
#         cur_params = generated_parameter
#         # 保存gamma值和lp_lower_bound到DataFrame
#         if cur_params is None:
#             print("生成参数失败，重新生成")
#             continue
#         res = pd.concat([res, pd.DataFrame({'gamma': [cur_params.theoretical_gamma], 'lp_lb': [cur_params.lp_lower_bound]})], ignore_index=True)
#
#         # print(cur_params.lp_lower_bound)
# #
#
# res = res.sort_values(by='gamma')
# res.to_csv('result/gamma变化的影响/lp_lower_bound_2.csv', index=False)
