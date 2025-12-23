"""
网络可视化脚本
可视化用户社交关系网络
"""

import sys
import os
from pathlib import Path
import argparse
from datetime import datetime
import pickle

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.visualization.network_viz import NetworkVisualizer


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='社交网络可视化')

    parser.add_argument(
        '--sample-method',
        type=str,
        default='balanced',
        choices=['balanced', 'degree', 'khop'],
        help='采样方法 (默认: balanced)'
    )

    parser.add_argument(
        '--n-samples',
        type=int,
        default=2000,
        help='采样节点数 (默认: 2000)'
    )

    parser.add_argument(
        '--k-hops',
        type=int,
        default=2,
        help='K跳采样的跳数 (默认: 2)'
    )

    parser.add_argument(
        '--n-seeds',
        type=int,
        default=100,
        help='K跳采样的种子节点数 (默认: 100)'
    )

    parser.add_argument(
        '--layout',
        type=str,
        default='spring',
        choices=['spring', 'kamada_kawai', 'circular'],
        help='图布局算法 (默认: spring)'
    )

    parser.add_argument(
        '--interactive',
        action='store_true',
        help='生成交互式HTML可视化 (需要安装pyvis)'
    )

    return parser.parse_args()


def main():
    """主函数:执行网络可视化"""
    args = parse_args()

    print("=" * 60)
    print("社交网络欺诈检测 - 网络可视化")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 配置路径
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data"
    figures_dir = base_dir / "outputs" / "figures"

    graph_input = data_dir / "interim" / "graph.pkl"

    # 检查输入文件
    if not graph_input.exists():
        print(f"错误: 找不到图对象文件: {graph_input}")
        print("请先运行: python scripts/02_feature_engineering.py")
        return

    print(f"✓ 找到图对象: {graph_input}")
    print()

    # ====================
    # 步骤1: 加载图对象
    # ====================
    print("步骤 1/5: 加载NetworkX图对象")
    print("-" * 60)

    with open(graph_input, 'rb') as f:
        G = pickle.load(f)

    print(f"✓ 图已加载")
    print(f"  节点数: {G.number_of_nodes():,}")
    print(f"  边数: {G.number_of_edges():,}")
    print(f"  图类型: {'有向图' if G.is_directed() else '无向图'}")
    print()

    # ====================
    # 步骤2: 初始化可视化器
    # ====================
    print("步骤 2/5: 初始化可视化器")
    print("-" * 60)

    visualizer = NetworkVisualizer(G)

    print(f"✓ 可视化器已初始化")
    print(f"  采样方法: {args.sample_method}")
    print(f"  采样节点数: {args.n_samples}")
    print()

    # ====================
    # 步骤3: 采样节点
    # ====================
    print("步骤 3/5: 采样节点")
    print("-" * 60)

    if args.sample_method == 'balanced':
        # 分层采样:保持正常/僵尸比例
        sampled_nodes = visualizer.sample_nodes_random(
            n_samples=args.n_samples,
            preserve_labels=True
        )

    elif args.sample_method == 'degree':
        # 度采样:高度 + 中度 + 低度
        n_high = int(args.n_samples * 0.25)
        n_medium = int(args.n_samples * 0.5)
        n_low = int(args.n_samples * 0.25)

        sampled_nodes = visualizer.sample_nodes_by_degree(
            n_high=n_high,
            n_medium=n_medium,
            n_low=n_low
        )

    elif args.sample_method == 'khop':
        # K跳采样:从种子节点扩展
        seed_nodes = visualizer.sample_nodes_random(
            n_samples=args.n_seeds,
            preserve_labels=True
        )

        sampled_nodes = visualizer.sample_subgraph_khop(
            seed_nodes=seed_nodes,
            k_hops=args.k_hops
        )

    print()

    # ====================
    # 步骤4: 提取子图并可视化
    # ====================
    print("步骤 4/5: 提取子图并可视化")
    print("-" * 60)

    subgraph = visualizer.extract_subgraph(sampled_nodes)
    print()

    # 网络可视化
    print("绘制网络图...")
    output_path = figures_dir / f"network_{args.sample_method}_{args.n_samples}nodes.png"
    visualizer.plot_network(
        subgraph,
        output_path=output_path,
        title=f"社交网络可视化 ({args.sample_method} 采样, {len(sampled_nodes)} 节点)",
        layout=args.layout,
        node_size=50,
        show_labels=False
    )
    print()

    # 交互式HTML可视化
    if args.interactive:
        print("创建交互式HTML可视化...")
        html_path = figures_dir / f"network_{args.sample_method}_interactive.html"
        visualizer.create_interactive_html(
            subgraph,
            output_path=html_path,
            title="社交网络交互式可视化"
        )
        print()

    # ====================
    # 步骤5: 度分布和聚类系数对比
    # ====================
    print("步骤 5/5: 生成对比图表")
    print("-" * 60)

    # 度分布对比
    print("绘制度分布对比图...")
    degree_output = figures_dir / "degree_distribution_comparison.png"
    visualizer.plot_degree_distribution(
        output_path=degree_output,
        compare_by_label=True
    )
    print()

    # 聚类系数对比
    print("绘制聚类系数对比图 (可能需要几分钟)...")
    clustering_output = figures_dir / "clustering_coefficient_comparison.png"
    visualizer.plot_clustering_coefficient(
        output_path=clustering_output,
        sample_size=10000
    )
    print()

    # 打印总结
    print("=" * 60)
    print("可视化完成总结")
    print("=" * 60)
    print(f"采样方法: {args.sample_method}")
    print(f"采样节点数: {len(sampled_nodes):,}")
    print(f"子图节点数: {subgraph.number_of_nodes():,}")
    print(f"子图边数: {subgraph.number_of_edges():,}")
    print()
    print("输出文件:")
    print(f"  - 网络图: {output_path}")
    if args.interactive:
        print(f"  - 交互式HTML: {html_path}")
    print(f"  - 度分布对比: {degree_output}")
    print(f"  - 聚类系数对比: {clustering_output}")
    print()
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print()
    print("提示:")
    print("  - 可以尝试不同的采样方法: --sample-method [balanced/degree/khop]")
    print("  - 可以调整采样数量: --n-samples 5000")
    print("  - 可以生成交互式可视化: --interactive")
    print()
    print("下一步: 运行对比分析")
    print("  python scripts/05_analysis_comparison.py")


if __name__ == "__main__":
    main()
