"""
用户基础特征提取模块
"""

import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class UserFeatureExtractor:
    """用户基础特征提取器"""

    def __init__(self):
        pass

    def extract_basic_features(self, users_df):
        """
        提取用户基础特征 (6维)

        Args:
            users_df: 预处理后的用户DataFrame

        Returns:
            特征DataFrame
        """
        logger.info("提取用户基础特征...")

        features = users_df[[
            'user_id',
            'gender',         # 性别: 0=女, 1=男
            'age',            # 年龄
            'age_group',      # 年龄分组: 0-5
            'activity_score', # 活跃度: 0-1
            'label'           # 标签: 0=正常, 1=僵尸
        ]].copy()

        # 添加派生特征
        features['is_young'] = (features['age'] < 25).astype('int8')  # 是否年轻用户
        features['is_high_activity'] = (features['activity_score'] > 0.7).astype('int8')  # 是否高活跃

        logger.info(f"提取了 {len(features.columns)} 维基础特征")
        logger.info(f"特征列: {list(features.columns)}")

        return features

    def get_feature_summary(self, features_df):
        """
        获取特征摘要统计

        Args:
            features_df: 特征DataFrame

        Returns:
            统计字典
        """
        summary = {}

        numeric_cols = features_df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != 'user_id':
                summary[col] = {
                    'mean': float(features_df[col].mean()),
                    'std': float(features_df[col].std()),
                    'min': float(features_df[col].min()),
                    'max': float(features_df[col].max()),
                    'median': float(features_df[col].median())
                }

        return summary


if __name__ == "__main__":
    # 测试代码
    extractor = UserFeatureExtractor()
