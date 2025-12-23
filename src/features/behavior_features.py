"""
行为特征提取模块
从用户行为数据中提取特征
"""

import pandas as pd
import numpy as np
from collections import Counter
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class BehaviorFeatureExtractor:
    """行为特征提取器"""

    def __init__(self):
        pass

    def extract_behavior_features(self, relations_df, user_list):
        """
        提取行为特征 (20-25维)

        Args:
            relations_df: 关系DataFrame
            user_list: 用户ID列表

        Returns:
            行为特征DataFrame
        """
        logger.info(f"为 {len(user_list):,} 个用户提取行为特征...")

        # 初始化特征字典
        user_behaviors = {uid: {
            'behavior_counts': np.zeros(6, dtype=int),
            'relation_counts': np.zeros(6, dtype=int),
            'unique_contents': set(),
            'unique_targets': set(),
            'total_actions': 0
        } for uid in user_list}

        # 聚合行为数据
        logger.info("聚合用户行为...")
        for _, row in relations_df.iterrows():
            user_a = int(row['user_a'])
            if user_a in user_behaviors:
                behavior_type = int(row['behavior_type'])
                relation_type = int(row['relation_type'])

                # 行为类型计数 (1-6)
                if 1 <= behavior_type <= 6:
                    user_behaviors[user_a]['behavior_counts'][behavior_type - 1] += 1

                # 关系类型计数 (0-5)
                if 0 <= relation_type <= 5:
                    user_behaviors[user_a]['relation_counts'][relation_type] += 1

                user_behaviors[user_a]['unique_contents'].add(int(row['content_id']))
                user_behaviors[user_a]['unique_targets'].add(int(row['user_b']))
                user_behaviors[user_a]['total_actions'] += 1

        # 构建特征
        logger.info("构建行为特征...")
        features = []

        for uid in user_list:
            behaviors = user_behaviors[uid]
            feature_dict = {'user_id': uid}

            # 1. 行为类型计数 (6维)
            for i in range(6):
                feature_dict[f'behavior_type_{i + 1}_count'] = int(behaviors['behavior_counts'][i])

            # 2. 关系类型计数 (6维)
            for i in range(6):
                feature_dict[f'relation_type_{i}_count'] = int(behaviors['relation_counts'][i])

            # 3. 多样性特征 (3维)
            feature_dict['unique_content_count'] = len(behaviors['unique_contents'])
            feature_dict['unique_target_count'] = len(behaviors['unique_targets'])
            feature_dict['total_actions'] = behaviors['total_actions']

            # 4. 比例特征 (4维)
            if behaviors['total_actions'] > 0:
                # 行为/关系类型占比 (12维)
                behavior_ratios = behaviors['behavior_counts'] / behaviors['total_actions']
                relation_ratios = behaviors['relation_counts'] / behaviors['total_actions']

                for i in range(6):
                    feature_dict[f'behavior_type_{i + 1}_ratio'] = float(behavior_ratios[i])
                for i in range(6):
                    feature_dict[f'relation_type_{i}_ratio'] = float(relation_ratios[i])

                # 每个内容平均行为数
                feature_dict['actions_per_content'] = (
                    behaviors['total_actions'] / max(len(behaviors['unique_contents']), 1)
                )

                # 行为多样性(熵)
                behavior_probs = behaviors['behavior_counts'] / behaviors['total_actions']
                behavior_probs = behavior_probs[behavior_probs > 0]
                if len(behavior_probs) > 0:
                    feature_dict['behavior_entropy'] = float(-np.sum(behavior_probs * np.log2(behavior_probs)))
                else:
                    feature_dict['behavior_entropy'] = 0.0

                # 最常见行为占比
                feature_dict['top_behavior_ratio'] = float(behaviors['behavior_counts'].max() / behaviors['total_actions'])

                # 目标重复率
                feature_dict['target_repeat_rate'] = float(
                    behaviors['total_actions'] / max(len(behaviors['unique_targets']), 1)
                )
            else:
                for i in range(6):
                    feature_dict[f'behavior_type_{i + 1}_ratio'] = 0.0
                for i in range(6):
                    feature_dict[f'relation_type_{i}_ratio'] = 0.0
                feature_dict['actions_per_content'] = 0.0
                feature_dict['behavior_entropy'] = 0.0
                feature_dict['top_behavior_ratio'] = 0.0
                feature_dict['target_repeat_rate'] = 0.0

            # 5. 行为模式特征 (2维)
            # 行为集中度 (标准差)
            if behaviors['total_actions'] > 0:
                behavior_std = float(np.std(behaviors['behavior_counts']))
                feature_dict['behavior_concentration'] = behavior_std
            else:
                feature_dict['behavior_concentration'] = 0.0

            # 关系多样性
            nonzero_relations = np.count_nonzero(behaviors['relation_counts'])
            feature_dict['relation_diversity'] = nonzero_relations

            features.append(feature_dict)

        features_df = pd.DataFrame(features)

        logger.info(f"提取了 {len(features_df.columns) - 1} 维行为特征")

        return features_df

    def extract_temporal_features(self, relations_df, user_list):
        """
        提取时间模式特征 (可选,如果数据有时间戳)

        Args:
            relations_df: 关系DataFrame
            user_list: 用户ID列表

        Returns:
            时间特征DataFrame
        """
        # 如果数据中没有时间信息,返回空DataFrame
        logger.info("时间特征暂未实现(需要时间戳数据)")
        return pd.DataFrame({'user_id': user_list})


if __name__ == "__main__":
    # 测试代码
    extractor = BehaviorFeatureExtractor()
