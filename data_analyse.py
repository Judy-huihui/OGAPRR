import os
import numpy as np
import tqdm
import pandas as pd
from sympy.tensor.tensor import tensor_heads

file_path = 'result/alpha变化的影响/'
original_file = 'original.csv'
estimate_file = 'estimate.csv'
# 读取文件
df_origin = pd.read_csv(os.path.join(file_path, original_file))
df_estimate = pd.read_csv(os.path.join(file_path, estimate_file))
# 只保留需要的列
df_origin = df_origin[['algorithm', 'CR']]
df_estimate = df_estimate[['algorithm', 'CR', 'alpha', 'sample_gap']]
# 只保留algorithm为'large-small'、'gamma-threshold' and 'large-small-modified'的行
df_origin = df_origin[df_origin['algorithm'].isin(['large-small', 'gamma-threshold', 'large-small-modified'])]
df_estimate = df_estimate[df_estimate['algorithm'].isin(['large-small', 'gamma-threshold', 'large-small-modified'])]

output_file = 'CR_gap.csv'
output_df = pd.DataFrame(columns=['algorithm', 'real_gap', 'alpha', 'theoretical_gap'])
alphas = df_estimate['alpha'].unique()
for algorithm in ['large-small', 'gamma-threshold', 'large-small-modified']:
    df_origin_algorithm = df_origin[df_origin['algorithm'] == algorithm]
    df_estimate_algorithm = df_estimate[df_estimate['algorithm'] == algorithm]

    for alpha in alphas:
        origin_CR = df_origin_algorithm['CR'].mean()
        estimate_CR = df_estimate_algorithm[df_estimate_algorithm['alpha'] == alpha]['CR'].mean()
        real_gap = np.round(abs(origin_CR - estimate_CR) / origin_CR, 6)
        theoretical_gap = df_estimate[df_estimate['alpha'] == alpha]['sample_gap'].mean()
        output_df = pd.concat([output_df, pd.DataFrame({'algorithm': [algorithm], 'real_gap': [real_gap],
                                                        'alpha': [alpha], 'theoretical_gap': [theoretical_gap]})],
                              ignore_index=True)
# 保存结果到CSV文件
output_df.to_csv(os.path.join(file_path, output_file), index=False)

original_file = 'Ts_origin.csv'
estimate_file = 'Ts_estimate.csv'
# 读取文件
df_origin = pd.read_csv(os.path.join(file_path, original_file))
df_estimate = pd.read_csv(os.path.join(file_path, estimate_file))
# 只保留需要的列
df_origin = df_origin[['algorithm', 'CR', 'T']]
df_estimate = df_estimate[['algorithm', 'CR', 'T', 'sample_gap']]
# 只保留algorithm为'large-small'、'gamma-threshold' and 'large-small-modified'的行
df_origin = df_origin[df_origin['algorithm'].isin(['large-small', 'gamma-threshold', 'large-small-modified'])]
df_estimate = df_estimate[df_estimate['algorithm'].isin(['large-small', 'gamma-threshold', 'large-small-modified'])]
output_file = 'Ts_result.csv'
output_df = pd.DataFrame(columns=['algorithm', 'real_gap', 'T', 'theoretical_gap'])
Ts = df_estimate['T'].unique()
for algorithm in ['large-small', 'gamma-threshold', 'large-small-modified']:
    df_origin_algorithm = df_origin[df_origin['algorithm'] == algorithm]
    df_estimate_algorithm = df_estimate[df_estimate['algorithm'] == algorithm]

    for T in Ts:
        origin_CR = df_origin_algorithm[df_origin_algorithm['T'] == T]['CR'].mean()
        estimate_CR = df_estimate_algorithm[df_estimate_algorithm['T'] == T]['CR'].mean()
        real_gap = np.round(abs(origin_CR - estimate_CR) / origin_CR, 6)
        theoretical_gap = df_estimate[df_estimate['T'] == T]['sample_gap'].mean()
        output_df = pd.concat([output_df, pd.DataFrame({'algorithm': [algorithm], 'real_gap': [real_gap],
                                                        'T': [T], 'theoretical_gap': [theoretical_gap]})],
                              ignore_index=True)
# 保存结果到CSV文件
output_df.to_csv(os.path.join(file_path, output_file), index=False)

# df = df[['T', 'algorithm', 'CR']]
# # 保留df['T']中值小于等于10000的行
# df = df[df['T'] <= 10000]
# df2 = df2[['T', 'algorithm', ' CR']]
# # df2的algorithm列的值需要修改为'sampled '+原值
# df2['algorithm'] = 'sampled ' + df2['algorithm']
# # 修改df2的CR列名为' CR'，以便与df合并
# df2.rename(columns={' CR': 'CR'}, inplace=True)
# # 合并两个DataFrame
# df = pd.concat([df, df2], ignore_index=True)
#
# Ts = df['T'].unique()
# algorithms = df['algorithm'].unique()
# # 计算每个算法每个T的平均CR，标准差CR
# mean_cr = df.groupby(['T', 'algorithm'])['CR'].mean().unstack()
# std_cr = df.groupby(['T', 'algorithm'])['CR'].std().unstack()
# print(mean_cr)
# print(std_cr)
# # 保存结果到CSV文件
# mean_cr.to_csv(os.path.join(file_path, 'mean_cr2.csv'))
# std_cr.to_csv(os.path.join(file_path, 'std_cr2.csv'))