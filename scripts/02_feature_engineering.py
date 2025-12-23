"""
特征工程脚本
整合所有特征提取模块,生成完整的特征集
"""

import sys
import os
from pathlib import Path
import pandas as pd
import json
from datetime import datetime

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessor import DataPreprocessor
from src.data.graph_builder import GraphBuilder
from src.features.user_features import UserFeatureExtractor
from src.features.network_features import NetworkFeatureExtractor
from src.features.behavior_features import BehaviorFeatureExtractor


def main():
    """主函数:执行完整的特征工程流程"""
    print("=" * 60)
    print("社交网络欺诈检测 - 特征工程")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 配置路径
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data"

    users_input = data_dir / "processed" / "users.parquet"
    relations_input = data_dir / "processed" / "relations_sampled.parquet"
    graph_output = data_dir / "interim" / "graph.pkl"
    features_output = data_dir / "processed" / "graph_features.parquet"
    stats_output = base_dir / "outputs" / "reports" / "feature_stats.json"

    # 检查输入文件
    if not users_input.exists():
        print(f"错误: 找不到用户数据文件: {users_input}")
        print("请先运行: python scripts/01_data_sampling.py")
        return

    if not relations_input.exists():
        print(f"错误: 找不到关系数据文件: {relations_input}")
        print("请先运行: python scripts/01_data_sampling.py")
        return

    print("✓ 找到输入文件")
    print()

    # ====================
    # 步骤1: 加载和预处理数据
    # ====================
    print("步骤 1/6: 加载和预处理数据")
    print("-" * 60)

    preprocessor = DataPreprocessor()

    # 加载数据
    print("加载用户数据...")
    users_df = pd.read_parquet(users_input)

    print("加载关系数据...")
    relations_df = pd.read_parquet(relations_input)
    print()

    # 预处理
    users_clean = preprocessor.preprocess_users(users_df)
    relations_clean = preprocessor.preprocess_relations(relations_df)
    print()

    # 过滤:只保留有效用户的边
    valid_user_ids = set(users_clean['user_id'])
    relations_clean = preprocessor.filter_relations_by_users(relations_clean, valid_user_ids)
    print()

    # ====================
    # 步骤2: 构建图
    # ====================
    print("步骤 2/6: 构建NetworkX图")
    print("-" * 60)

    builder = GraphBuilder(directed=True)
    G = builder.build_graph_from_relations(relations_clean, add_edge_attributes=False)
    builder.add_user_attributes(users_clean)
    builder.save_graph(graph_output)
    print()

    # ====================
    # 步骤3: 提取用户基础特征
    # ====================
    print("步骤 3/6: 提取用户基础特征 (6-8维)")
    print("-" * 60)

    user_extractor = UserFeatureExtractor()
    user_features = user_extractor.extract_basic_features(users_clean)
    print(f"✓ 用户基础特征: {user_features.shape}")
    print()

    # ====================
    # 步骤4: 提取网络拓扑特征
    # ====================
    print("步骤 4/6: 提取网络拓扑特征 (15-20维) [需要较长时间]")
    print("-" * 60)
    print("提示: 这一步可能需要30分钟-2小时,具体取决于图的大小...")
    print()

    network_extractor = NetworkFeatureExtractor(G)

    # 获取在图中的用户列表
    users_in_graph = list(G.nodes())
    print(f"图中节点数: {len(users_in_graph):,}")

    # 提取拓扑特征
    network_features = network_extractor.extract_all_features(users_in_graph)
    print(f"✓ 网络拓扑特征: {network_features.shape}")
    print()

    # 提取社区特征
    print("提取社区特征...")
    community_features = network_extractor.extract_community_features(users_in_graph)
    print(f"✓ 社区特征: {community_features.shape}")
    print()

    # ====================
    # 步骤5: 提取行为特征
    # ====================
    print("步骤 5/6: 提取行为特征 (20-25维)")
    print("-" * 60)

    behavior_extractor = BehaviorFeatureExtractor()
    behavior_features = behavior_extractor.extract_behavior_features(
        relations_clean,
        users_in_graph
    )
    print(f"✓ 行为特征: {behavior_features.shape}")
    print()

    # ====================
    # 步骤6: 合并所有特征
    # ====================
    print("步骤 6/6: 合并特征并保存")
    print("-" * 60)

    # 合并特征
    print("合并所有特征...")
    final_features = user_features.merge(network_features, on='user_id', how='left')
    final_features = final_features.merge(community_features, on='user_id', how='left')
    final_features = final_features.merge(behavior_features, on='user_id', how='left')

    # 填充缺失值(对于不在图中的用户)
    final_features = final_features.fillna(0)

    print(f"✓ 最终特征集: {final_features.shape}")
    print(f"  特征维度: {final_features.shape[1] - 1} 维 (不含user_id)")
    print()

    # 保存特征
    features_output.parent.mkdir(parents=True, exist_ok=True)
    final_features.to_parquet(features_output, compression='snappy', index=False)
    print(f"✓ 特征已保存到: {features_output}")
    print()

    # 生成特征统计报告
    print("生成特征统计报告...")
    stats = {
        'timestamp': datetime.now().isoformat(),
        'n_users': int(len(final_features)),
        'n_features': int(final_features.shape[1] - 1),
        'feature_list': [col for col in final_features.columns if col not in ['user_id', 'label']],
        'label_distribution': {
            'normal': int((final_features['label'] == 0).sum()),
            'bot': int((final_features['label'] == 1).sum()),
            'bot_ratio': float((final_features['label'] == 1).mean())
        },
        'feature_summary': {}
    }

    # 计算每个特征的统计信息
    for col in final_features.columns:
        if col not in ['user_id', 'label'] and pd.api.types.is_numeric_dtype(final_features[col]):
            stats['feature_summary'][col] = {
                'mean': float(final_features[col].mean()),
                'std': float(final_features[col].std()),
                'min': float(final_features[col].min()),
                'max': float(final_features[col].max())
            }

    # 保存统计报告
    stats_output.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_output, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"✓ 统计报告已保存到: {stats_output}")
    print()

    # 打印总结
    print("=" * 60)
    print("特征工程完成总结")
    print("=" * 60)
    print(f"总用户数: {len(final_features):,}")
    print(f"总特征维度: {final_features.shape[1] - 1} 维")
    print()
    print("特征分类:")
    print(f"  - 用户基础特征: 6-8 维")
    print(f"  - 网络拓扑特征: 15-20 维")
    print(f"  - 社区特征: 2 维")
    print(f"  - 行为特征: 20-25 维")
    print()
    print("输出文件:")
    print(f"  - 特征集: {features_output}")
    print(f"  - 图对象: {graph_output}")
    print(f"  - 统计报告: {stats_output}")
    print()
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    print()
    print("下一步: 运行模型训练")
    print("  python scripts/04_model_training.py")


if __name__ == "__main__":
    main()
