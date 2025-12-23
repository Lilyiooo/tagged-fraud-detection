"""
网络拓扑特征提取模块 (核心模块)
提取15-20维图网络特征
"""

import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class NetworkFeatureExtractor:
    """网络拓扑特征提取器"""

    def __init__(self, G):
        """
        初始化

        Args:
            G: NetworkX图对象
        """
        self.G = G
        self.is_directed = G.is_directed()

    def extract_all_features(self, node_list=None):
        """
        提取所有网络拓扑特征

        Args:
            node_list: 要提取特征的节点列表,None表示所有节点

        Returns:
            特征DataFrame
        """
        if node_list is None:
            node_list = list(self.G.nodes())

        logger.info(f"为 {len(node_list):,} 个节点提取网络拓扑特征...")

        # 初始化特征字典
        features = {node: {'user_id': node} for node in node_list}

        # 1. 度中心性特征
        self._extract_degree_features(features, node_list)

        # 2. PageRank
        self._extract_pagerank(features, node_list)

        # 3. 聚类系数
        self._extract_clustering_coefficient(features, node_list)

        # 4. 三角形计数
        self._extract_triangles(features, node_list)

        # 5. K-core核心数
        self._extract_core_number(features, node_list)

        # 6. 平均邻居度
        self._extract_average_neighbor_degree(features, node_list)

        # 7. 中心性指标 (采样计算,避免太慢)
        self._extract_centrality_features(features, node_list)

        # 转换为DataFrame
        features_df = pd.DataFrame.from_dict(features, orient='index')
        features_df = features_df.reset_index(drop=True)

        logger.info(f"提取了 {len(features_df.columns)-1} 维网络拓扑特征")
        logger.info(f"特征列: {[col for col in features_df.columns if col != 'user_id']}")

        return features_df

    def _extract_degree_features(self, features, node_list):
        """提取度中心性特征 (4-5维)"""
        logger.info("提取度中心性特征...")

        if self.is_directed:
            in_degree = dict(self.G.in_degree())
            out_degree = dict(self.G.out_degree())

            for node in node_list:
                in_d = in_degree.get(node, 0)
                out_d = out_degree.get(node, 0)

                features[node]['in_degree'] = in_d
                features[node]['out_degree'] = out_d
                features[node]['total_degree'] = in_d + out_d
                features[node]['degree_ratio'] = out_d / max(in_d, 1)  # 出度/入度比
        else:
            degree = dict(self.G.degree())
            for node in node_list:
                features[node]['degree'] = degree.get(node, 0)

    def _extract_pagerank(self, features, node_list):
        """提取PageRank特征 (1维)"""
        logger.info("计算PageRank...")

        try:
            pagerank = nx.pagerank(self.G, max_iter=50, tol=1e-4)
            for node in node_list:
                features[node]['pagerank'] = pagerank.get(node, 0.0)
        except Exception as e:
            logger.warning(f"PageRank计算失败: {e}, 使用默认值0")
            for node in node_list:
                features[node]['pagerank'] = 0.0

    def _extract_clustering_coefficient(self, features, node_list):
        """提取聚类系数 (1维)"""
        logger.info("计算聚类系数...")

        G_undirected = self.G.to_undirected() if self.is_directed else self.G
        clustering = nx.clustering(G_undirected)

        for node in node_list:
            features[node]['clustering_coef'] = clustering.get(node, 0.0)

    def _extract_triangles(self, features, node_list):
        """提取三角形计数 (1维)"""
        logger.info("计算三角形...")

        G_undirected = self.G.to_undirected() if self.is_directed else self.G
        triangles = nx.triangles(G_undirected)

        for node in node_list:
            features[node]['triangles'] = triangles.get(node, 0)

    def _extract_core_number(self, features, node_list):
        """提取K-core核心数 (1维)"""
        logger.info("计算K-core核心数...")

        try:
            G_undirected = self.G.to_undirected() if self.is_directed else self.G
            core_number = nx.core_number(G_undirected)

            for node in node_list:
                features[node]['core_number'] = core_number.get(node, 0)
        except Exception as e:
            logger.warning(f"K-core计算失败: {e}")
            for node in node_list:
                features[node]['core_number'] = 0

    def _extract_average_neighbor_degree(self, features, node_list):
        """提取平均邻居度 (1维)"""
        logger.info("计算平均邻居度...")

        avg_neighbor_degree = nx.average_neighbor_degree(self.G)

        for node in node_list:
            features[node]['avg_neighbor_degree'] = avg_neighbor_degree.get(node, 0.0)

    def _extract_centrality_features(self, features, node_list, sample_size=1000):
        """提取中心性特征 (2-3维, 采样计算)"""
        logger.info(f"计算中心性特征 (采样 {sample_size} 个节点)...")

        # 中介中心性 (采样计算,太慢)
        try:
            betweenness = nx.betweenness_centrality(
                self.G,
                k=min(sample_size, len(self.G)),
                normalized=True
            )
            for node in node_list:
                features[node]['betweenness'] = betweenness.get(node, 0.0)
        except Exception as e:
            logger.warning(f"中介中心性计算失败: {e}")
            for node in node_list:
                features[node]['betweenness'] = 0.0

        # 接近中心性 (对于大图可能很慢,跳过或采样)
        logger.info("跳过接近中心性(计算量大)...")

    def extract_community_features(self, node_list=None):
        """
        提取社区特征 (2维)

        Args:
            node_list: 节点列表

        Returns:
            社区特征DataFrame
        """
        if node_list is None:
            node_list = list(self.G.nodes())

        logger.info("进行社区检测 (Louvain算法)...")

        try:
            G_undirected = self.G.to_undirected() if self.is_directed else self.G
            communities = nx.community.louvain_communities(G_undirected, seed=42)

            # 构建节点到社区的映射
            node_to_community = {}
            community_sizes = {}

            for i, comm in enumerate(communities):
                community_sizes[i] = len(comm)
                for node in comm:
                    node_to_community[node] = i

            # 提取特征
            features = []
            for node in node_list:
                comm_id = node_to_community.get(node, -1)
                features.append({
                    'user_id': node,
                    'community_size': community_sizes.get(comm_id, 0)
                })

            features_df = pd.DataFrame(features)

            logger.info(f"检测到 {len(communities)} 个社区")
            logger.info(f"最大社区大小: {max(community_sizes.values()):,}")

            return features_df

        except Exception as e:
            logger.error(f"社区检测失败: {e}")
            return pd.DataFrame({
                'user_id': node_list,
                'community_size': 0
            })


if __name__ == "__main__":
    # 测试代码
    pass
