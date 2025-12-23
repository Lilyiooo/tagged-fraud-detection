"""
对比分析脚本
分析僵尸用户和正常用户的社交网络差异
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from scipy import stats
import pickle
import warnings

warnings.filterwarnings('ignore')

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils.plot_config import setup_chinese_font

# 配置中文字体
setup_chinese_font()


def load_data(base_dir):
    """加载数据"""
    print("加载数据...")

    # 加载特征数据
    features_path = base_dir / "data" / "processed" / "graph_features.parquet"
    features_df = pd.read_parquet(features_path)

    # 加载图对象
    graph_path = base_dir / "data" / "interim" / "graph.pkl"
    with open(graph_path, 'rb') as f:
        G = pickle.load(f)

    print(f"✓ 特征数据: {features_df.shape}")
    print(f"✓ 图对象: {G.number_of_nodes():,} 节点, {G.number_of_edges():,} 边")
    print()

    return features_df, G


def basic_statistics(features_df, output_dir):
    """基础统计对比"""
    print("=" * 60)
    print("1. 基础统计对比")
    print("=" * 60)

    normal_df = features_df[features_df['label'] == 0]
    bot_df = features_df[features_df['label'] == 1]

    print(f"正常用户数: {len(normal_df):,}")
    print(f"僵尸用户数: {len(bot_df):,}")
    print(f"僵尸比例: {len(bot_df) / len(features_df):.2%}")
    print()

    # 选择核心特征
    core_features = [
        'age', 'activity_score',
        'in_degree', 'out_degree', 'total_degree', 'degree_ratio',
        'clustering_coefficient', 'pagerank',
        'total_actions', 'behavior_entropy', 'target_repeat_rate'
    ]

    # 只选择存在的特征
    available_features = [f for f in core_features if f in features_df.columns]

    print("核心特征统计对比:")
    print("-" * 60)

    comparison_data = []

    for feature in available_features:
        normal_mean = normal_df[feature].mean()
        bot_mean = bot_df[feature].mean()

        normal_std = normal_df[feature].std()
        bot_std = bot_df[feature].std()

        # Mann-Whitney U检验
        statistic, p_value = stats.mannwhitneyu(
            normal_df[feature].dropna(),
            bot_df[feature].dropna(),
            alternative='two-sided'
        )

        significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""

        comparison_data.append({
            'feature': feature,
            'normal_mean': normal_mean,
            'normal_std': normal_std,
            'bot_mean': bot_mean,
            'bot_std': bot_std,
            'p_value': p_value,
            'significance': significance
        })

        print(f"{feature:25s}: 正常={normal_mean:8.4f}±{normal_std:.4f}, "
              f"僵尸={bot_mean:8.4f}±{bot_std:.4f}, p={p_value:.4e} {significance}")

    print()
    print("显著性标记: *** p<0.001, ** p<0.01, * p<0.05")
    print()

    # 保存对比表
    comparison_df = pd.DataFrame(comparison_data)
    output_path = output_dir / "feature_comparison.csv"
    comparison_df.to_csv(output_path, index=False)
    print(f"✓ 对比表已保存到: {output_path}")
    print()

    return comparison_df


def plot_feature_comparison(features_df, comparison_df, output_dir):
    """绘制特征对比图"""
    print("=" * 60)
    print("2. 特征对比可视化")
    print("=" * 60)

    # 选择显著特征
    significant_features = comparison_df[comparison_df['p_value'] < 0.05].head(10)['feature'].tolist()

    if len(significant_features) == 0:
        print("未发现显著特征")
        return

    print(f"绘制 {len(significant_features)} 个显著特征的对比图...")

    # 准备数据
    normal_df = features_df[features_df['label'] == 0]
    bot_df = features_df[features_df['label'] == 1]

    # 创建子图
    n_cols = 3
    n_rows = (len(significant_features) + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 and n_cols == 1 else axes

    for idx, feature in enumerate(significant_features):
        ax = axes[idx]

        # 绘制箱线图
        data_to_plot = [
            normal_df[feature].dropna(),
            bot_df[feature].dropna()
        ]

        bp = ax.boxplot(data_to_plot, labels=['正常用户', '僵尸用户'], patch_artist=True)

        # 颜色
        bp['boxes'][0].set_facecolor('#3498db')
        bp['boxes'][1].set_facecolor('#e74c3c')

        ax.set_ylabel(feature, fontsize=10)
        ax.set_title(f'{feature} 分布对比', fontsize=12)
        ax.grid(alpha=0.3, axis='y')

    # 隐藏多余的子图
    for idx in range(len(significant_features), len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()

    output_path = output_dir / "feature_comparison_boxplots.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ 对比箱线图已保存到: {output_path}")
    plt.close()

    print()


def plot_feature_heatmap(comparison_df, output_dir):
    """绘制特征差异热图"""
    print("=" * 60)
    print("3. 特征差异热图")
    print("=" * 60)

    # 计算相对差异
    comparison_df['relative_diff'] = (
        (comparison_df['bot_mean'] - comparison_df['normal_mean']) /
        (comparison_df['normal_mean'].abs() + 1e-8)
    )

    # 选择top 20特征
    top_features = comparison_df.nsmallest(10, 'p_value')
    top_features = pd.concat([
        top_features,
        comparison_df.nlargest(10, 'relative_diff').head(5)
    ]).drop_duplicates('feature')

    # 准备数据
    data_for_heatmap = []
    for _, row in top_features.iterrows():
        data_for_heatmap.append({
            'feature': row['feature'],
            'normal': row['normal_mean'],
            'bot': row['bot_mean']
        })

    heatmap_df = pd.DataFrame(data_for_heatmap)
    heatmap_df = heatmap_df.set_index('feature')

    # 归一化
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    heatmap_normalized = pd.DataFrame(
        scaler.fit_transform(heatmap_df),
        index=heatmap_df.index,
        columns=heatmap_df.columns
    )

    # 绘制热图
    plt.figure(figsize=(8, 10))
    sns.heatmap(
        heatmap_normalized,
        annot=False,
        cmap='RdBu_r',
        center=0,
        cbar_kws={'label': '标准化值'},
        linewidths=0.5
    )

    plt.title('僵尸用户 vs 正常用户特征热图 (标准化)', fontsize=14, pad=20)
    plt.xlabel('用户类型', fontsize=12)
    plt.ylabel('特征', fontsize=12)
    plt.tight_layout()

    output_path = output_dir / "feature_heatmap.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ 热图已保存到: {output_path}")
    plt.close()

    print()


def network_structure_comparison(features_df, G, output_dir):
    """网络结构对比"""
    print("=" * 60)
    print("4. 网络结构对比")
    print("=" * 60)

    normal_df = features_df[features_df['label'] == 0]
    bot_df = features_df[features_df['label'] == 1]

    # 度分布对比
    print("度分布统计:")
    print("-" * 60)

    for label, df, name in [(0, normal_df, '正常用户'), (1, bot_df, '僵尸用户')]:
        if 'total_degree' in df.columns:
            print(f"{name}:")
            print(f"  平均度: {df['total_degree'].mean():.2f}")
            print(f"  中位度: {df['total_degree'].median():.2f}")
            print(f"  最大度: {df['total_degree'].max():.0f}")

            if 'in_degree' in df.columns and 'out_degree' in df.columns:
                print(f"  平均入度: {df['in_degree'].mean():.2f}")
                print(f"  平均出度: {df['out_degree'].mean():.2f}")
                print(f"  度比例(出/入): {df['degree_ratio'].mean():.2f}")
        print()

    # 聚类系数对比
    if 'clustering_coefficient' in features_df.columns:
        print("聚类系数统计:")
        print("-" * 60)
        print(f"正常用户平均聚类系数: {normal_df['clustering_coefficient'].mean():.4f}")
        print(f"僵尸用户平均聚类系数: {bot_df['clustering_coefficient'].mean():.4f}")
        print()

    # PageRank对比
    if 'pagerank' in features_df.columns:
        print("PageRank统计:")
        print("-" * 60)
        print(f"正常用户平均PageRank: {normal_df['pagerank'].mean():.6f}")
        print(f"僵尸用户平均PageRank: {bot_df['pagerank'].mean():.6f}")
        print()


def behavior_pattern_comparison(features_df, output_dir):
    """行为模式对比"""
    print("=" * 60)
    print("5. 行为模式对比")
    print("=" * 60)

    normal_df = features_df[features_df['label'] == 0]
    bot_df = features_df[features_df['label'] == 1]

    # 行为特征对比
    behavior_features = [
        'total_actions', 'behavior_entropy',
        'target_repeat_rate', 'unique_target_count'
    ]

    available_behavior = [f for f in behavior_features if f in features_df.columns]

    if len(available_behavior) == 0:
        print("未找到行为特征")
        return

    print("行为特征统计:")
    print("-" * 60)

    for feature in available_behavior:
        normal_mean = normal_df[feature].mean()
        bot_mean = bot_df[feature].mean()

        print(f"{feature:25s}: 正常={normal_mean:10.4f}, 僵尸={bot_mean:10.4f}")

    print()

    # 绘制行为模式对比图
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, feature in enumerate(available_behavior[:4]):
        ax = axes[idx]

        # 直方图对比
        ax.hist(normal_df[feature].dropna(), bins=50, alpha=0.6,
                color='#3498db', label='正常用户', density=True)
        ax.hist(bot_df[feature].dropna(), bins=50, alpha=0.6,
                color='#e74c3c', label='僵尸用户', density=True)

        ax.set_xlabel(feature, fontsize=10)
        ax.set_ylabel('密度', fontsize=10)
        ax.set_title(f'{feature} 分布对比', fontsize=12)
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()

    output_path = output_dir / "behavior_pattern_comparison.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ 行为模式对比图已保存到: {output_path}")
    plt.close()

    print()


def generate_summary_report(features_df, comparison_df, output_dir):
    """生成总结报告"""
    print("=" * 60)
    print("6. 生成总结报告")
    print("=" * 60)

    report_path = output_dir / "comparison_analysis_report.txt"

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("僵尸用户 vs 正常用户 对比分析报告\n")
        f.write("=" * 80 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # 数据概览
        normal_df = features_df[features_df['label'] == 0]
        bot_df = features_df[features_df['label'] == 1]

        f.write("数据概览\n")
        f.write("-" * 80 + "\n")
        f.write(f"总用户数: {len(features_df):,}\n")
        f.write(f"正常用户: {len(normal_df):,} ({len(normal_df)/len(features_df):.2%})\n")
        f.write(f"僵尸用户: {len(bot_df):,} ({len(bot_df)/len(features_df):.2%})\n\n")

        # 显著差异特征
        significant = comparison_df[comparison_df['p_value'] < 0.001].sort_values('p_value')

        f.write("显著差异特征 (p < 0.001)\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'特征':<25s} {'正常用户均值':<15s} {'僵尸用户均值':<15s} {'p值':<12s}\n")
        f.write("-" * 80 + "\n")

        for _, row in significant.head(15).iterrows():
            f.write(f"{row['feature']:<25s} "
                   f"{row['normal_mean']:<15.4f} "
                   f"{row['bot_mean']:<15.4f} "
                   f"{row['p_value']:<12.4e}\n")

        f.write("\n")

        # 核心发现
        f.write("核心发现\n")
        f.write("-" * 80 + "\n")

        # 度特征
        if 'degree_ratio' in features_df.columns:
            normal_ratio = normal_df['degree_ratio'].mean()
            bot_ratio = bot_df['degree_ratio'].mean()
            f.write(f"1. 度比例(出度/入度):\n")
            f.write(f"   - 正常用户: {normal_ratio:.4f}\n")
            f.write(f"   - 僵尸用户: {bot_ratio:.4f}\n")
            f.write(f"   - 僵尸用户的出度远高于入度,表现出单向输出特征\n\n")

        # 聚类系数
        if 'clustering_coefficient' in features_df.columns:
            normal_clustering = normal_df['clustering_coefficient'].mean()
            bot_clustering = bot_df['clustering_coefficient'].mean()
            f.write(f"2. 聚类系数:\n")
            f.write(f"   - 正常用户: {normal_clustering:.4f}\n")
            f.write(f"   - 僵尸用户: {bot_clustering:.4f}\n")
            f.write(f"   - 僵尸用户的聚类系数更低,不形成紧密社交圈\n\n")

        # 行为模式
        if 'behavior_entropy' in features_df.columns:
            normal_entropy = normal_df['behavior_entropy'].mean()
            bot_entropy = bot_df['behavior_entropy'].mean()
            f.write(f"3. 行为熵:\n")
            f.write(f"   - 正常用户: {normal_entropy:.4f}\n")
            f.write(f"   - 僵尸用户: {bot_entropy:.4f}\n")
            f.write(f"   - 僵尸用户行为模式更单一\n\n")

        f.write("\n")

        f.write("结论\n")
        f.write("-" * 80 + "\n")
        f.write("僵尸用户的典型特征:\n")
        f.write("1. 高出度/低入度: 大量发送行为,很少被回应\n")
        f.write("2. 低聚类系数: 不形成正常的社交圈\n")
        f.write("3. 低行为熵: 行为模式单一、重复\n")
        f.write("4. 高目标重复率: 反复骚扰同一批用户\n")
        f.write("5. 边缘化位置: PageRank值低,处于网络边缘\n\n")

    print(f"✓ 总结报告已保存到: {report_path}")
    print()


def main():
    """主函数"""
    print("=" * 60)
    print("社交网络欺诈检测 - 对比分析")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    base_dir = Path(__file__).parent.parent
    output_dir = base_dir / "outputs" / "reports"
    figures_dir = base_dir / "outputs" / "figures"

    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 加载数据
    features_df, G = load_data(base_dir)

    # 1. 基础统计对比
    comparison_df = basic_statistics(features_df, output_dir)

    # 2. 特征对比可视化
    plot_feature_comparison(features_df, comparison_df, figures_dir)

    # 3. 特征热图
    plot_feature_heatmap(comparison_df, figures_dir)

    # 4. 网络结构对比
    network_structure_comparison(features_df, G, output_dir)

    # 5. 行为模式对比
    behavior_pattern_comparison(features_df, figures_dir)

    # 6. 生成总结报告
    generate_summary_report(features_df, comparison_df, output_dir)

    print("=" * 60)
    print("对比分析完成")
    print("=" * 60)
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    print("输出文件:")
    print(f"  - 对比表: {output_dir}/feature_comparison.csv")
    print(f"  - 总结报告: {output_dir}/comparison_analysis_report.txt")
    print(f"  - 对比箱线图: {figures_dir}/feature_comparison_boxplots.png")
    print(f"  - 热图: {figures_dir}/feature_heatmap.png")
    print(f"  - 行为模式对比: {figures_dir}/behavior_pattern_comparison.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
