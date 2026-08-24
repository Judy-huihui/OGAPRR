import pandas as pd
import math
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# 增加聚类数，希望出现中物品

df = pd.read_csv('jobs.csv')

result = df.groupby('job_id').agg({
    'submit_time': 'first',  # 保留第一个submit_time
    'duration': 'max',
    'cpu': 'sum',
    'memory': 'sum'
}).reset_index()

# 调整列顺序（可选）
result = result[['job_id', 'submit_time', 'duration', 'cpu', 'memory']]

result = result[result['cpu'] < 80]
result = result[result['duration'] < 1000]
# result['duration'] = result['duration'].round(1)

result['submit_time'] = result['submit_time'] / 20
result['submit_time'] = result['submit_time'].apply(math.ceil)
result['duration'] = result['duration'] / 20
result['duration'] = result['duration'].apply(math.ceil)
# result['duration'] = result['duration'].round().astype(int)


# 1. 描述性统计分析
print("1. 描述性统计分析:")
print("-" * 40)

# 对每个数值列进行统计分析
for col in ['duration', 'cpu', 'memory']:
    print(f"\n{col.upper()} 的统计信息:")
    print(f"  样本数量: {len(result[col])}")
    print(f"  平均值: {result[col].mean():.4f}")
    print(f"  中位数: {result[col].median():.4f}")
    print(f"  标准差: {result[col].std():.4f}")
    print(f"  最小值: {result[col].min():.4f}")
    print(f"  25%分位数: {result[col].quantile(0.25):.4f}")
    print(f"  75%分位数: {result[col].quantile(0.75):.4f}")
    print(f"  最大值: {result[col].max():.4f}")
    print(f"  偏度: {result[col].skew():.4f} (正偏度表示右偏，负偏度表示左偏)")
    print(f"  峰度: {result[col].kurtosis():.4f} (正峰度表示尖峰，负峰度表示平峰)")

print("\n" + "=" * 60)

# 2. 相关性分析
print("\n2. 相关性分析:")
print("-" * 40)
correlation_matrix = result[['duration', 'cpu', 'memory']].corr()
print("相关性矩阵:")
print(correlation_matrix)

print("\n" + "=" * 60)

# 3. 创建可视化图表
# print("\n3. 创建可视化图表...")
# print("-" * 40)
#
# # 创建子图
# fig, axes = plt.subplots(2, 3, figsize=(15, 10))
# fig.suptitle('作业资源使用分布分析', fontsize=16, fontweight='bold')
#
# # 3.1 duration分布
# axes[0, 0].hist(result['duration'], bins=5, edgecolor='black', alpha=0.7, color='skyblue')
# axes[0, 0].set_title('Duration 分布直方图')
# axes[0, 0].set_xlabel('Duration')
# axes[0, 0].set_ylabel('频数')
#
# axes[0, 1].boxplot(result['duration'])
# axes[0, 1].set_title('Duration 箱线图')
# axes[0, 1].set_ylabel('Duration')
#
# # 3.2 cpu分布
# axes[0, 2].bar(range(len(result)), result['cpu'], color='lightgreen', alpha=0.7)
# axes[0, 2].set_title('CPU 使用分布')
# axes[0, 2].set_xlabel('作业索引')
# axes[0, 2].set_ylabel('CPU总和')
#
# # 3.3 memory分布
# axes[1, 0].hist(result['memory'], bins=5, edgecolor='black', alpha=0.7, color='orange')
# axes[1, 0].set_title('Memory 分布直方图')
# axes[1, 0].set_xlabel('Memory')
# axes[1, 0].set_ylabel('频数')
#
# axes[1, 1].boxplot(result['memory'])
# axes[1, 1].set_title('Memory 箱线图')
# axes[1, 1].set_ylabel('Memory')
#
# # 3.4 散点图：duration vs cpu
# axes[1, 2].scatter(result['duration'], result['cpu'], s=100, alpha=0.7, color='red')
# axes[1, 2].set_title('Duration vs CPU 散点图')
# axes[1, 2].set_xlabel('Duration')
# axes[1, 2].set_ylabel('CPU')
#
# plt.tight_layout()
# plt.show()

# 4. 创建综合统计表
print("\n4. 综合统计表:")
print("-" * 40)
stat_summary = result[['duration', 'cpu', 'memory']].describe().T
stat_summary['变异系数'] = result[['duration', 'cpu', 'memory']].std() / result[['duration', 'cpu', 'memory']].mean()
print(stat_summary)

# 5. 异常值检测
print("\n5. 异常值检测 (基于IQR方法):")
print("-" * 40)

for col in ['duration', 'cpu', 'memory']:
    Q1 = result[col].quantile(0.25)
    Q3 = result[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = result[(result[col] < lower_bound) | (result[col] > upper_bound)]
    if len(outliers) > 0:
        print(f"{col} 的异常值 ({len(outliers)}个):")
        for idx, row in outliers.iterrows():
            print(f"  Job {row['job_id']}: {row[col]:.4f}")
    else:
        print(f"{col} 没有检测到异常值")

print("\n" + "=" * 60)

# 6. 分布形态分析
print("\n6. 分布形态分析:")
print("-" * 40)

for col in ['duration', 'cpu', 'memory']:
    data = result[col]
    skewness = data.skew()
    kurt = data.kurtosis()

    # 判断分布形态
    if abs(skewness) < 0.5:
        skew_type = "基本对称"
    elif skewness > 0.5:
        skew_type = "右偏（正偏）"
    else:
        skew_type = "左偏（负偏）"

    if abs(kurt) < 0.5:
        kurt_type = "与正态分布相似"
    elif kurt > 0.5:
        kurt_type = "尖峰分布"
    else:
        kurt_type = "平峰分布"

    print(f"{col}: {skew_type} (偏度={skewness:.3f}), {kurt_type} (峰度={kurt:.3f})")

# # 7. 资源使用效率分析（可选）
# print("\n7. 资源使用效率分析:")
# print("-" * 40)

# # 计算资源使用密度：duration / (cpu + memory)
# result['resource_density'] = result['duration'] / (result['cpu'] + result['memory'])
# print("资源使用密度 (duration/(cpu+memory)):")
# for idx, row in result.iterrows():
#     print(f"  Job {row['job_id']}: {row['resource_density']:.2f}")
# print(f"  平均资源使用密度: {result['resource_density'].mean():.2f}")

print("\n" + "=" * 60)
print("分析完成！")


from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 方法2：使用K-means聚类
print("\n方法2：K-means聚类")

# 准备特征数据
X = result[['duration', 'cpu']].values

# 数据标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 使用肘部法则确定最佳聚类数
inertias = []
K_range = range(1, min(15, len(result)+1))  # 最多尝试5个聚类或样本数减1

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# 绘制肘部图
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.grid(True)
plt.show()

# 根据肘部法则或直接选择聚类数
optimal_k = 14  # 可以基于肘部图选择

# 使用最优聚类数进行聚类
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
result['kmeans_cluster'] = kmeans.fit_predict(X_scaled)

print(f"\nK-means聚类结果 (k={optimal_k}):")
print(result[['job_id', 'duration', 'cpu', 'kmeans_cluster']])

# 可视化聚类结果
plt.figure(figsize=(10, 6))
colors = [
    '#1f77b4',  # 蓝色
    '#ff7f0e',  # 橙色
    '#2ca02c',  # 绿色
    '#d62728',  # 红色
    '#9467bd',  # 紫色
    '#8c564b',  # 棕色
    '#e377c2',  # 粉色
    '#7f7f7f',  # 灰色
    '#bcbd22',  # 黄绿色
    "#2ea6b6",   # 青色
    "#cdabe6",  # 淡紫色
    "#f5b7b1",  # 淡红色
    "#f7dc6f",  # 淡黄色
    "#aec7e8",  # 淡蓝色
]

for i in range(optimal_k):
    cluster_points = result[result['kmeans_cluster'] == i]
    plt.scatter(cluster_points['duration'], cluster_points['cpu'],
                c=colors[i], s=100, label=f'Cluster {i}')

plt.xlabel('Duration')
plt.ylabel('CPU')
plt.title(f'K-means Clustering (k={optimal_k})')
plt.legend()
plt.grid(True)
plt.show()

# 计算每个聚类的统计信息
print("\nK-means聚类统计信息:")
kmeans_stats = result.groupby('kmeans_cluster').agg({
    'duration': ['count', 'mean', 'std', 'min', 'max'],
    'cpu': ['mean', 'std', 'min', 'max']
})
print(kmeans_stats)
print("\n" + "="*60)

result = result.sort_values('submit_time', ignore_index=True)
# 保存结果到新的CSV文件
result.to_csv('aggregated_jobs.csv', index=False)

kmeans_stats.to_csv('aggregated_jobs_stats.csv', index=True)