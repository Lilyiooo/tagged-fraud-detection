"""
网络可视化模块
实现社交网络的可视化功能
"""

import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import List, Optional, Tuple
import warnings
import sys

warnings.filterwarnings('ignore')

# 添加项目根目录到路径以导入配置模块
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.plot_config import setup_chinese_font

# 配置中文字体
setup_chinese_font()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class NetworkVisualizer:
    """网络可视化器"""

    def __init__(self, graph: nx.Graph):
        """
        初始化

        Args:
            graph: NetworkX图对象
        """
        self.G = graph
        self.color_map = {
            0: '#3498db',  # 正常用户 - 蓝色
            1: '#e74c3c'   # 僵尸用户 - 红色
        }

    def sample_nodes_random(self, n_samples: int, preserve_labels: bool = True) -> List:
        """
        随机采样节点

        Args:
            n_samples: 采样节点数
            preserve_labels: 是否保持标签比例

        Returns:
            采样的节点列表
        """
        logger.info(f"随机采样 {n_samples} 个节点...")

        all_nodes = list(self.G.nodes())

        if not preserve_labels:
            # 完全随机采样
            sampled = np.random.choice(all_nodes, size=min(n_samples, len(all_nodes)), replace=False)
            return list(sampled)

        # 分层采样:保持正常/僵尸比例
        normal_nodes = [n for n in all_nodes if self.G.nodes[n].get('label', 0) == 0]
        bot_nodes = [n for n in all_nodes if self.G.nodes[n].get('label', 0) == 1]

        n_bots = len(bot_nodes)
        n_normals = len(normal_nodes)
        total = n_bots + n_normals

        if total == 0:
            return []

        # 计算采样数
        bot_ratio = n_bots / total
        n_sample_bots = int(n_samples * bot_ratio)
        n_sample_normals = n_samples - n_sample_bots

        # 采样
        sampled_bots = np.random.choice(bot_nodes, size=min(n_sample_bots, n_bots), replace=False)
        sampled_normals = np.random.choice(normal_nodes, size=min(n_sample_normals, n_normals), replace=False)

        sampled = list(sampled_bots) + list(sampled_normals)

        logger.info(f"✓ 采样完成: {len(sampled_normals)} 正常用户, {len(sampled_bots)} 僵尸用户")

        return sampled

    def sample_nodes_by_degree(
        self,
        n_high: int = 500,
        n_medium: int = 1000,
        n_low: int = 500
    ) -> List:
        """
        按度采样节点

        Args:
            n_high: 高度节点数 (top)
            n_medium: 中度节点数 (middle)
            n_low: 低度节点数 (bottom)

        Returns:
            采样的节点列表
        """
        logger.info(f"按度采样节点: {n_high} 高度 + {n_medium} 中度 + {n_low} 低度...")

        # 计算度
        degrees = dict(self.G.degree())
        sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)

        # 采样
        high_degree = [n for n, d in sorted_nodes[:n_high]]
        low_degree = [n for n, d in sorted_nodes[-n_low:]]

        # 中度:从中间部分随机采样
        middle_start = n_high
        middle_end = len(sorted_nodes) - n_low
        middle_nodes = [n for n, d in sorted_nodes[middle_start:middle_end]]

        if len(middle_nodes) > n_medium:
            medium_degree = list(np.random.choice(middle_nodes, size=n_medium, replace=False))
        else:
            medium_degree = middle_nodes

        sampled = high_degree + medium_degree + low_degree

        logger.info(f"✓ 采样完成: {len(sampled)} 个节点")

        return sampled

    def sample_subgraph_khop(
        self,
        seed_nodes: List,
        k_hops: int = 2
    ) -> List:
        """
        K跳邻居采样

        Args:
            seed_nodes: 种子节点列表
            k_hops: 跳数

        Returns:
            采样的节点列表
        """
        logger.info(f"从 {len(seed_nodes)} 个种子节点进行 {k_hops} 跳采样...")

        sampled = set(seed_nodes)

        for seed in seed_nodes:
            if seed not in self.G:
                continue

            # BFS扩展k跳
            visited = {seed: 0}
            queue = [seed]

            while queue:
                node = queue.pop(0)
                depth = visited[node]

                if depth >= k_hops:
                    continue

                # 获取邻居
                neighbors = list(self.G.neighbors(node))

                for neighbor in neighbors:
                    if neighbor not in visited:
                        visited[neighbor] = depth + 1
                        queue.append(neighbor)
                        sampled.add(neighbor)

        logger.info(f"✓ 采样完成: {len(sampled)} 个节点")

        return list(sampled)

    def extract_subgraph(self, nodes: List) -> nx.Graph:
        """
        提取子图

        Args:
            nodes: 节点列表

        Returns:
            子图
        """
        logger.info(f"提取子图: {len(nodes)} 个节点...")

        subgraph = self.G.subgraph(nodes).copy()

        logger.info(f"✓ 子图: {subgraph.number_of_nodes()} 节点, {subgraph.number_of_edges()} 边")

        return subgraph

    def plot_network(
        self,
        subgraph: nx.Graph,
        output_path: Optional[Path] = None,
        title: str = "社交网络可视化",
        layout: str = 'spring',
        node_size: int = 50,
        figsize: Tuple[int, int] = (16, 12),
        show_labels: bool = False
    ):
        """
        绘制网络图

        Args:
            subgraph: 子图
            output_path: 输出路径
            title: 标题
            layout: 布局算法 ('spring', 'kamada_kawai', 'circular')
            node_size: 节点大小
            figsize: 图片尺寸
            show_labels: 是否显示标签
        """
        logger.info(f"绘制网络图: {subgraph.number_of_nodes()} 节点, {subgraph.number_of_edges()} 边...")

        plt.figure(figsize=figsize)

        # 选择布局
        if layout == 'spring':
            pos = nx.spring_layout(subgraph, k=0.5, iterations=50, seed=42)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(subgraph)
        elif layout == 'circular':
            pos = nx.circular_layout(subgraph)
        else:
            pos = nx.spring_layout(subgraph, seed=42)

        # 节点颜色
        node_colors = []
        for node in subgraph.nodes():
            label = subgraph.nodes[node].get('label', 0)
            node_colors.append(self.color_map.get(label, '#95a5a6'))

        # 绘制
        nx.draw_networkx_nodes(
            subgraph,
            pos,
            node_color=node_colors,
            node_size=node_size,
            alpha=0.7
        )

        nx.draw_networkx_edges(
            subgraph,
            pos,
            alpha=0.2,
            width=0.5,
            arrows=True,
            arrowsize=8
        )

        if show_labels:
            nx.draw_networkx_labels(
                subgraph,
                pos,
                font_size=8
            )

        plt.title(title, fontsize=16, pad=20)

        # 图例
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=self.color_map[0], label='正常用户'),
            Patch(facecolor=self.color_map[1], label='僵尸用户')
        ]
        plt.legend(handles=legend_elements, loc='upper right', fontsize=12)

        plt.axis('off')
        plt.tight_layout()

        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"✓ 图片已保存到: {output_path}")

        plt.close()

    def plot_degree_distribution(
        self,
        output_path: Optional[Path] = None,
        compare_by_label: bool = True,
        figsize: Tuple[int, int] = (14, 6)
    ):
        """
        绘制度分布对比图

        Args:
            output_path: 输出路径
            compare_by_label: 是否对比正常用户和僵尸用户
            figsize: 图片尺寸
        """
        logger.info("绘制度分布图...")

        if compare_by_label:
            # 分别统计正常用户和僵尸用户的度
            normal_degrees = []
            bot_degrees = []

            for node in self.G.nodes():
                degree = self.G.degree(node)
                label = self.G.nodes[node].get('label', 0)

                if label == 0:
                    normal_degrees.append(degree)
                else:
                    bot_degrees.append(degree)

            # 绘制对比图
            fig, axes = plt.subplots(1, 2, figsize=figsize)

            # 正常用户度分布
            axes[0].hist(normal_degrees, bins=50, color=self.color_map[0], alpha=0.7, edgecolor='black')
            axes[0].set_xlabel('度 (Degree)', fontsize=12)
            axes[0].set_ylabel('频数', fontsize=12)
            axes[0].set_title(f'正常用户度分布 (n={len(normal_degrees):,})', fontsize=14)
            axes[0].set_yscale('log')
            axes[0].grid(alpha=0.3)

            # 僵尸用户度分布
            axes[1].hist(bot_degrees, bins=50, color=self.color_map[1], alpha=0.7, edgecolor='black')
            axes[1].set_xlabel('度 (Degree)', fontsize=12)
            axes[1].set_ylabel('频数', fontsize=12)
            axes[1].set_title(f'僵尸用户度分布 (n={len(bot_degrees):,})', fontsize=14)
            axes[1].set_yscale('log')
            axes[1].grid(alpha=0.3)

            plt.tight_layout()

        else:
            # 整体度分布
            degrees = [d for n, d in self.G.degree()]

            plt.figure(figsize=figsize)
            plt.hist(degrees, bins=50, color='#3498db', alpha=0.7, edgecolor='black')
            plt.xlabel('度 (Degree)', fontsize=12)
            plt.ylabel('频数', fontsize=12)
            plt.title('整体度分布', fontsize=14)
            plt.yscale('log')
            plt.grid(alpha=0.3)
            plt.tight_layout()

        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"✓ 图片已保存到: {output_path}")

        plt.close()

    def plot_clustering_coefficient(
        self,
        output_path: Optional[Path] = None,
        sample_size: int = 10000,
        figsize: Tuple[int, int] = (12, 6)
    ):
        """
        绘制聚类系数对比图

        Args:
            output_path: 输出路径
            sample_size: 采样大小 (计算聚类系数较慢)
            figsize: 图片尺寸
        """
        logger.info("计算聚类系数...")

        # 采样节点
        all_nodes = list(self.G.nodes())
        if len(all_nodes) > sample_size:
            sampled_nodes = np.random.choice(all_nodes, size=sample_size, replace=False)
        else:
            sampled_nodes = all_nodes

        # 计算聚类系数
        clustering = nx.clustering(self.G, nodes=sampled_nodes)

        # 分别统计
        normal_clustering = []
        bot_clustering = []

        for node, coeff in clustering.items():
            label = self.G.nodes[node].get('label', 0)
            if label == 0:
                normal_clustering.append(coeff)
            else:
                bot_clustering.append(coeff)

        # 绘制
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # 正常用户
        axes[0].hist(normal_clustering, bins=30, color=self.color_map[0], alpha=0.7, edgecolor='black')
        axes[0].set_xlabel('聚类系数', fontsize=12)
        axes[0].set_ylabel('频数', fontsize=12)
        axes[0].set_title(f'正常用户聚类系数 (均值={np.mean(normal_clustering):.3f})', fontsize=14)
        axes[0].grid(alpha=0.3)

        # 僵尸用户
        axes[1].hist(bot_clustering, bins=30, color=self.color_map[1], alpha=0.7, edgecolor='black')
        axes[1].set_xlabel('聚类系数', fontsize=12)
        axes[1].set_ylabel('频数', fontsize=12)
        axes[1].set_title(f'僵尸用户聚类系数 (均值={np.mean(bot_clustering):.3f})', fontsize=14)
        axes[1].grid(alpha=0.3)

        plt.tight_layout()

        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"✓ 图片已保存到: {output_path}")

        plt.close()

    def create_interactive_html(
        self,
        subgraph: nx.Graph,
        output_path: Path,
        title: str = "社交网络交互式可视化"
    ):
        """
        创建交互式HTML可视化

        Args:
            subgraph: 子图
            output_path: 输出路径
            title: 标题
        """
        try:
            from pyvis.network import Network
        except ImportError:
            logger.warning("PyVis未安装,跳过交互式可视化")
            return

        logger.info("创建交互式HTML可视化...")

        # 创建PyVis网络
        net = Network(
            height='800px',
            width='100%',
            bgcolor='#ffffff',
            font_color='black',
            directed=isinstance(subgraph, nx.DiGraph)
        )

        # 添加节点
        for node in subgraph.nodes():
            label = subgraph.nodes[node].get('label', 0)
            color = self.color_map.get(label, '#95a5a6')

            title_text = f"用户 {node}<br>标签: {'僵尸' if label == 1 else '正常'}"

            net.add_node(
                node,
                label=str(node),
                color=color,
                title=title_text,
                size=10
            )

        # 添加边
        for edge in subgraph.edges():
            net.add_edge(edge[0], edge[1])

        # 设置物理布局
        net.set_options("""
        {
          "physics": {
            "barnesHut": {
              "gravitationalConstant": -8000,
              "springLength": 250,
              "springConstant": 0.001
            },
            "minVelocity": 0.75
          }
        }
        """)

        # 保存
        output_path.parent.mkdir(parents=True, exist_ok=True)
        net.save_graph(str(output_path))

        logger.info(f"✓ 交互式HTML已保存到: {output_path}")


if __name__ == "__main__":
    # 测试代码
    pass
